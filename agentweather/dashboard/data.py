import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

LAT, LON = 24.8607, 67.0011
TTL_DATA, TTL_MODELS = 600, 6 * 3600          # seconds: live tables every 10 min, model registry every 6 h
GROUPS = {  # key -> (feature group, version, columns to leave out because they are large and not shown)
    "features": ("weather_features", 3, None), "ledger": ("forecast_ledger", 1, None),
    "alerts": ("alert_log", 1, None), "reports": ("weather_report_log", 1, None),
    "calls": ("agent_call_log", 1, ["prompt"]), "drift": ("drift_log", 1, None),
}
MODEL_NAMES = {"aw_target_aqi": "rmse", "aw_target_temp": "rmse", "aw_target_humidity": "rmse", "aw_target_uv": "rmse",
               "aw_target_wind_speed": "rmse", "aw_target_wind_u": "rmse", "aw_target_wind_v": "rmse",
               "aw_rain_probability": "brier"}

def secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name, default)

@st.cache_resource(ttl=3600)
def project():
    import hopsworks
    return hopsworks.login(api_key_value=secret("HOPSWORKS_API_KEY"), project=secret("HOPSWORKS_PROJECT"))

@st.cache_resource
def store():
    return {"data": None, "models": None, "at": 0.0, "models_at": 0.0, "meta": {}, "lock": threading.Lock()}

def _read(fs, key):
    name, version, drop = GROUPS[key]
    fg = fs.get_feature_group(name, version=version)
    if drop:
        try:
            return fg.select_except(drop).read()
        except Exception:
            pass
    return fg.read()

def _model(mr, name, metric):
    m = mr.get_best_model(name, metric, "min")
    tm = {k: v for k, v in dict(m.training_metrics).items() if isinstance(v, (int, float))}
    return {"model": name, "version": m.version, **tm}

def _post(out):
    f = out["features"]
    if not f.empty:
        f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True)
        out["features"] = f.sort_values("timestamp").set_index("timestamp")
    for k in ("alerts", "reports", "calls", "drift"):
        if not out[k].empty:
            out[k]["timestamp"] = pd.to_datetime(out[k]["timestamp"], utc=True)
            out[k] = out[k].sort_values("timestamp").reset_index(drop=True)
    return out

def load_all(fs, mr, progress=lambda msg: None, want_models=True):
    """Read every table (and the model registry) in parallel. A table that fails in a thread is retried once, alone."""
    out, models, failed = {}, [], []
    def job(kind, key):
        try:
            return kind, key, (_read(fs, key) if kind == "g" else _model(mr, key, MODEL_NAMES[key])), None
        except Exception as e:
            return kind, key, None, e
    tasks = [("g", k) for k in GROUPS] + ([("m", n) for n in MODEL_NAMES] if want_models else [])
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(job, *t) for t in tasks]):
            kind, key, res, err = fut.result()
            if err is not None:
                failed.append((kind, key)); continue
            if kind == "g":
                out[key] = res; progress(GROUPS[key][0].replace("_", " "))
            else:
                models.append(res)
    for kind, key in failed:                       # second chance, one at a time
        kind, key, res, err = job(kind, key)
        if err is None and kind == "g":
            out[key] = res; progress(GROUPS[key][0].replace("_", " ") + " (retry)")
        elif err is None:
            models.append(res)
        else:
            print(f"WARNING dashboard: cannot load {key}: {err}")
            if kind == "g": out[key] = pd.DataFrame()
    return _post(out), (pd.DataFrame(models) if want_models else None)

def get_data(force=False):
    """Returns (data dict, meta dict). Cached for 10 minutes for everyone; shows a live progress box while reading."""
    s = store()
    def fresh():
        return s["data"] is not None and time.time() - s["at"] < TTL_DATA
    if fresh() and not force:
        return s["data"], s["meta"]
    with st.status("Reading the latest data from Hopsworks ...", expanded=True) as status:
        with s["lock"]:
            if fresh() and not force:
                status.update(label="Data is up to date", state="complete", expanded=False)
                return s["data"], s["meta"]
            t0 = time.time()
            try:
                status.write("Connecting to Hopsworks ...")
                p = project()
                fs, mr = p.get_feature_store(), p.get_model_registry()
                want = s["models"] is None or time.time() - s["models_at"] > TTL_MODELS
                status.write("Reading tables in parallel ...")
                data, models = load_all(fs, mr, status.write, want)
                if models is not None:
                    s["models"], s["models_at"] = models, time.time()
                data["models"] = s["models"] if s["models"] is not None else pd.DataFrame()
                s["data"], s["at"] = data, time.time()
                s["meta"] = {"at": pd.Timestamp.now(tz="UTC"), "seconds": round(time.time() - t0, 1)}
                status.update(label=f"Data updated in {s['meta']['seconds']} s", state="complete", expanded=False)
            except Exception as e:
                if s["data"] is None:
                    status.update(label="Could not read data", state="error")
                    st.error(f"Could not connect to Hopsworks: {e}")
                    st.stop()
                status.update(label="Hopsworks not reachable - showing the last data we have", state="error", expanded=False)
    return s["data"], s["meta"]

@st.cache_data(ttl=300, show_spinner=False)
def live_now():
    """Current conditions straight from Open-Meteo (no key needed). Returns None if the service is unreachable."""
    try:
        w = requests.get("https://api.open-meteo.com/v1/forecast", timeout=6, params={
            "latitude": LAT, "longitude": LON, "timezone": "Asia/Karachi", "wind_speed_unit": "ms",
            "current": "temperature_2m,relative_humidity_2m,is_day,precipitation,cloud_cover,wind_speed_10m,wind_direction_10m,weather_code,uv_index"})
        w.raise_for_status(); c = w.json()["current"]
        out = {"time": pd.Timestamp(c["time"]).tz_localize("Asia/Karachi").tz_convert("UTC"), "temp": c.get("temperature_2m"),
               "humidity": c.get("relative_humidity_2m"), "night": c.get("is_day") == 0, "precip": c.get("precipitation"),
               "cloud": c.get("cloud_cover"), "wind": c.get("wind_speed_10m"), "wind_dir": c.get("wind_direction_10m"),
               "code": c.get("weather_code"), "uv": c.get("uv_index"), "aqi": None, "pm25": None}
        try:
            a = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=6, params={
                "latitude": LAT, "longitude": LON, "timezone": "Asia/Karachi", "current": "us_aqi,pm2_5"})
            a.raise_for_status(); ac = a.json()["current"]
            out["aqi"], out["pm25"] = ac.get("us_aqi"), ac.get("pm2_5")
        except Exception:
            pass
        return out
    except Exception as e:
        print("WARNING dashboard: live conditions unavailable:", e)
        return None


@st.cache_data(ttl=1800, show_spinner=False)
def history_fill(days=8):
    """Hourly measurements of the last days from Open-Meteo, used only to fill hours missing in the feature store."""
    try:
        w = requests.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
            "latitude": LAT, "longitude": LON, "timezone": "UTC", "wind_speed_unit": "ms", "past_days": days, "forecast_days": 1,
            "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,uv_index,precipitation"})
        w.raise_for_status(); h = w.json()["hourly"]
        df = pd.DataFrame({"temp_owm": h["temperature_2m"], "humidity_owm": h["relative_humidity_2m"], "wind_speed": h["wind_speed_10m"],
                           "uv_index": h["uv_index"], "precip_mm": h["precipitation"]}, index=pd.to_datetime(h["time"], utc=True))
        try:
            a = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=10, params={
                "latitude": LAT, "longitude": LON, "timezone": "UTC", "past_days": days, "forecast_days": 1, "hourly": "us_aqi"})
            a.raise_for_status(); ah = a.json()["hourly"]
            df["aqi"] = pd.Series(ah["us_aqi"], index=pd.to_datetime(ah["time"], utc=True))
        except Exception:
            pass
        return df
    except Exception as e:
        print("WARNING dashboard: history fill unavailable:", e)
        return pd.DataFrame()