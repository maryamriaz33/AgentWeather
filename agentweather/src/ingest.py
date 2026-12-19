import requests
import pandas as pd
from datetime import datetime, timezone
from config import LAT, LON, OPENWEATHER_KEY, AQICN_TOKEN

def fetch_openweather():
    url = "https://api.openweathermap.org/data/2.5/weather"
    r = requests.get(url, params={"lat": LAT, "lon": LON, "appid": OPENWEATHER_KEY, "units": "metric"}, timeout=15)
    r.raise_for_status()
    d = r.json()
    return {
        "temp_owm": d["main"]["temp"],
        "humidity_owm": d["main"]["humidity"],
        "pressure": d["main"]["pressure"],
        "wind_speed": d["wind"]["speed"],
        "wind_deg": d["wind"].get("deg"),
        "precip_mm": d.get("rain", {}).get("1h", 0.0),
        "clouds": d["clouds"]["all"],
    }

def fetch_aqicn():
    r = requests.get(f"https://api.waqi.info/feed/geo:{LAT};{LON}/", params={"token": AQICN_TOKEN}, timeout=15)
    r.raise_for_status()
    d = r.json()["data"]
    iaqi = d.get("iaqi", {})
    return {
        "aqi": d["aqi"],
        "pm25": iaqi.get("pm25", {}).get("v"),
        "pm10": iaqi.get("pm10", {}).get("v"),
        "no2": iaqi.get("no2", {}).get("v"),
        "o3": iaqi.get("o3", {}).get("v"),
    }

def fetch_openmeteo():
    r = requests.get("https://api.open-meteo.com/v1/forecast",
                     params={"latitude": LAT, "longitude": LON, "current": "uv_index,precipitation_probability"}, timeout=15)
    r.raise_for_status()
    c = r.json()["current"]
    return {"uv_index": c.get("uv_index"), "rain_prob": c.get("precipitation_probability")}

def safe(fn):
    try:
        return fn()
    except Exception as e:
        print(f"[WARN] {fn.__name__} failed: {e}")
        return {}

def fetch_all():
    row = {"timestamp": datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)}
    for fn in (fetch_openweather, fetch_aqicn, fetch_openmeteo):
        row.update(safe(fn))
    return pd.DataFrame([row])

if __name__ == "__main__":
    print(fetch_all().T)