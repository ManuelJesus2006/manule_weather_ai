import os
import httpx
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
app = FastAPI()

# --- 1. HERRAMIENTAS DEL AGENTE ---

def obtener_tiempo_por_coordenadas(
    lat: float, lon: float, fecha: str | None = None
) -> dict:
    """Obtiene la previsión del tiempo (actual y próximos 15 días) dadas una latitud y longitud.
    Si se indica 'fecha' (formato YYYY-MM-DD), incluye también los datos por horas de ese día concreto."""
    hourly_param = (
    "&hourly=temperature_2m,relative_humidity_2m,precipitation_probability,weather_code,cloud_cover,wind_speed_10m"
    if fecha
    else ""
    )
    url = (
    f"https://api.open-meteo.com/v1/forecast"
    f"?latitude={lat}&longitude={lon}"
    f"&daily=temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,precipitation_probability_max,weather_code,cloud_cover_mean,wind_speed_10m_max"
    f"{hourly_param}"
    f"&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,cloud_cover,wind_speed_10m"
    f"&forecast_days=15"
    f"&timezone=auto"
    )
    data = httpx.get(url, timeout=10.0).json()

    # Si pidió una fecha concreta, filtramos hourly para enviar solo las 24h de ese día
    if fecha and "hourly" in data and "time" in data["hourly"]:
        hourly = data["hourly"]
        indices = [i for i, t in enumerate(hourly["time"]) if t.startswith(fecha)]
        data["hourly"] = {
            key: [vals[i] for i in indices] for key, vals in hourly.items()
        }

    return data


def obtener_tiempo_por_ciudad(ciudad: str, fecha: str | None = None) -> dict:
    """Busca las coordenadas de una ciudad y devuelve su previsión del tiempo.
    IMPORTANTE: Traduce siempre 'ciudad' a su nombre en inglés o internacional (ej. 'Reikiavik' -> 'Reykjavik', 'Londres' -> 'London', 'Nueva York' -> 'New York').
    Si el usuario pregunta por una hora concreta de un día, pasa 'fecha' en formato YYYY-MM-DD."""
    geo_resp = httpx.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": ciudad, "count": 1},
        timeout=10.0,
    ).json()
    if not geo_resp.get("results"):
        return {"error": f"No se encontró la ciudad '{ciudad}'."}
    lugar = geo_resp["results"][0]
    tiempo = obtener_tiempo_por_coordenadas(
        lugar["latitude"], lugar["longitude"], fecha=fecha
    )
    tiempo["ciudad_resuelta"] = f"{lugar['name']}, {lugar.get('country', '')}"
    return tiempo


@app.get("/health")
def health():
    return {"status": "ok"}

# --- 2. MODELO DE PETICIÓN DESDE FLUTTER ---

class MensajeHistorial(BaseModel):
    role: str  # "user" o "model"
    text: str

class ChatRequest(BaseModel):
    message: str
    history: list[MensajeHistorial] = []
    lat: float | None = None
    lon: float | None = None
    idioma: str = "es"

# --- 3. ENDPOINT /chat ---

@app.post("/chat")
def chat(req: ChatRequest):
    fecha_hoy = datetime.now().strftime("%Y-%m-%d")

    # Solo le damos la herramienta de coordenadas si Flutter nos ha enviado lat y lon
    tools = [obtener_tiempo_por_ciudad]
    if req.lat is not None and req.lon is not None:
        tools.append(obtener_tiempo_por_coordenadas)
        ubicacion_ctx = f"Las coordenadas actuales del usuario son lat={req.lat}, lon={req.lon}."
    else:
        ubicacion_ctx = (
            "NO se conocen las coordenadas del usuario. Si pregunta por 'mi ubicación' "
            "sin decir ciudad, NO inventes datos: dile amablemente que active la ubicación "
            "o que te indique el nombre de una ciudad."
        )

    system_instruction = (
        f"Hoy es {fecha_hoy}. Eres el asistente meteorológico de la app ManuleWeather. "
        f"Detecta el idioma del último mensaje del usuario y responde SIEMPRE en ese mismo idioma "
        f"(si es ambiguo, usa '{req.idioma}'). "
        f"{ubicacion_ctx} "
        f"Si el usuario pregunta por una fecha pasada o fuera del rango de los próximos 15 días "
        f"(es decir, una fecha que no aparece en los datos devueltos por la herramienta), "
        f"NO inventes ni estimes el tiempo: dile amablemente que solo dispones de previsión para los próximos 15 días. "
        f"REGLA ESTRICTA: Tu único tema es el tiempo, el clima y consejos relacionados (ropa, paraguas, viento, etc.). "
        f"Si el usuario te insulta, dice tonterías o pregunta sobre cualquier otro tema que no sea el tiempo, "
        f"NO entres al trapo ni respondas a ese tema: contesta en una sola frase educada y neutral "
        f"recordándole que solo puedes ayudarle con el pronóstico del tiempo. "
        f"Cuando uses la herramienta obtener_tiempo_por_ciudad, pasa siempre el nombre de la ciudad en inglés o su nombre internacional oficial (por ejemplo, 'Reykjavik' en vez de 'Reikiavik'), pero responde siempre al usuario en su propio idioma. "
    )

    # Convertir historial al formato de google-genai
    contents = [
        types.Content(role=m.role, parts=[types.Part.from_text(text=m.text)])
        for m in req.history
    ]
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=req.message)]))

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=tools,
            ),
        )
        return {"reply": response.text}

    except errors.APIError as e:
        if e.code == 429:
            raise HTTPException(status_code=429, detail="rate_limit")
        raise HTTPException(status_code=503, detail="ai_unavailable")