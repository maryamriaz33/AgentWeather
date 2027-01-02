"""Live data layer for the Flask dashboard. No Streamlit.

A background thread keeps everything in memory:
  * current conditions (OpenWeather, Open-Meteo fallback) every 3 minutes
  * Hopsworks tables every DATA_EVERY seconds (default 10 minutes)
  * the model registry every 6 hours
Requests never wait for Hopsworks: they read what is already in memory.
"""
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(HERE, "..", "..", ".env"))
    load_dotenv()
except Exception:
    pass

LAT, LON = 24.8607, 67.0011
LIVE_EVERY = 180
FILL_EVERY = 1800
MODELS_EVERY = 6 * 3600
DATA_EVERY = int(os.getenv("DATA_EVERY", "600"))

GROUPS = {  # key -> (feature group, version, columns left out because they are large and not shown)
    "features": ("weather_features", 3, None), "ledger": ("forecast_ledger", 1, None),
    "alerts": ("alert_log", 1, None), "reports": ("weather_report_log", 1, None),
    "calls": ("agent_call_log", 1, ["prompt"]), "drift": ("drift_log", 1, None),
}
MODEL_NAMES = {"aw_target_aqi": False, "aw_target_temp": False, "aw_target_humidity": False, "aw_target_uv": False,
               "aw_target_wind_speed": False, "aw_target_wind_u": False, "aw_target_wind_v": False, "aw_rain_probability": True}


class Store:
    def __init__(self):
        self.lock = threading.RLock()
        self.data = None            # dict of DataFrames
        self.live = None
        self.fill = pd.DataFrame()
        self.models = None
        self.version = 0            # grows whenever something visible changes
        self.loaded_at = None
        self.error = ""
        self.project = None
        self._started = False
        self._stamp = {"live": 0.0, "fill": 0.0, "data": 0.0, "models": 0.0}

    # ------------------------------------------------------------ Hopsworks
    def login(self):
        if self.project is None:
            import hopsworks
            self.project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"), project=os.getenv("HOPSWORKS_PROJECT"))
        return self.project

    def fs(self):
        return self.login().get_feature_store()

    def _read(self, fs, key):
        name, version, drop = GROUPS[key]
        fg = fs.get_feature_group(name, version=version)
        if drop:
            try:
                return fg.select_except(drop).read()
            except Exception:
                pass
        return fg.read()

    def _model(self, mr, name, rain):
        from registry_utils import best_model
        m = best_model(mr, name, rain)
        tm = {k: v for k, v in dict(m.training_metrics).items() if isinstance(v, (int, float))}
        return {"model": name, "version": m.version, "desc": str(getattr(m, "description", "") or ""), **tm}

    @staticmethod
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

    def load_all(self, want_models):
        p = self.login()
        fs, mr = p.get_feature_store(), p.get_model_registry()
        out, models, failed = {}, [], []

        def job(kind, key):
            try:
                return kind, key, (self._read(fs, key) if kind == "g" else self._model(mr, key, MODEL_NAMES[key])), None
            except Exception as e:
                return kind, key, None, e

        tasks = [("g", k) for k in GROUPS] + ([("m", n) for n in MODEL_NAMES] if want_models else [])
        with ThreadPoolExecutor(max_workers=6) as ex:
            for fut in as_completed([ex.submit(job, *t) for t in tasks]):
                kind, key, res, err = fut.result()
                if err is not None:
                    failed.append((kind, key)); continue
                out[key] = res
                if kind == "m":
                    models.append(res); out.pop(key)
        for kind, key in failed:                      # second chance, one at a time
            kind, key, res, err = job(kind, key)
            if err is None and kind == "g":
                out[key] = res
            elif err is None:
                models.append(res)
            else:
                print(f"WARNING web: cannot load {key}: {err}", flush=True)
                if kind == "g":
                    out[key] = pd.DataFrame()
        return self._post(out), (pd.DataFrame(models) if want_models else None)

    def refresh_data(self):
        want = self.models is None or time.time() - self._stamp["models"] > MODELS_EVERY
        data, models = self.load_all(want)
        with self.lock:
            if models is not None:
                self.models = models; self._stamp["models"] = time.time()
            data["models"] = self.models if self.models is not None else pd.DataFrame()
            self.data = data
            self.loaded_at = pd.Timestamp.now(tz="UTC")
            self.error = ""
            self._stamp["data"] = time.time()
            self.version += 1

    # ------------------------------------------------------------ live sources
    def refresh_live(self):
        lv = live_now()
        with self.lock:
            if lv:
                self.live = lv
                self.version += 1
            self._stamp["live"] = time.time()

    def refresh_fill(self):
        df = history_fill()
        with self.lock:
            if len(df):
                self.fill = df
            self._stamp["fill"] = time.time()

    # ------------------------------------------------------------ background loop
    def start(self):
        with self.lock:
            if self._started:
                return
            self._started = True
        threading.Thread(target=self._loop, daemon=True, name="aw-refresher").start()

    def _loop(self):
        while True:
            now = time.time()
            try:
                if now - self._stamp["live"] > LIVE_EVERY:
                    self.refresh_live()
                if now - self._stamp["fill"] > FILL_EVERY:
                    self.refresh_fill()
            except Exception as e:
                print("WARNING web: live refresh failed:", e, flush=True)
            try:
                if now - self._stamp["data"] > (DATA_EVERY if self.data is not None else 0):
                    self.refresh_data()
            except Exception as e:
                self.error = f"{type(e).__name__}: {str(e)[:160]}"
                self.project = None                     # log in again next time
                self._stamp["data"] = time.time() - DATA_EVERY + 30       # retry in 30 seconds
                print("WARNING web: Hopsworks refresh failed:", self.error, flush=True)
            time.sleep(5)

    # ------------------------------------------------------------ snapshot for requests
    def snapshot(self):
        with self.lock:
            return {"data": self.data, "live": self.live, "fill": self.fill, "version": self.version,
                    "loaded_at": self.loaded_at, "error": self.error}

    def add_alert_rows(self, rows):
        """Show alerts the dashboard just wrote to the journal without waiting for the next read."""
        with self.lock:
            if self.data is None or not rows:
                return
            add = pd.DataFrame(rows)
            add["timestamp"] = pd.to_datetime(add["timestamp"], utc=True)
            cur = self.data.get("alerts", pd.DataFrame())
            self.data["alerts"] = pd.concat([cur, add], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
            self.version += 1


# ------------------------------------------------------------------ current conditions
OWM_CODE = {2: 95, 3: 51, 5: 61, 6: 71, 7: 45}


def _owm_code(i):
    if i == 800: return 0
    if i in (801, 802): return 2
    if i in (803, 804): return 3
    return OWM_CODE.get(i // 100, 3)


def live_now():
    """Temperature, humidity, wind and conditions from OpenWeather (same source as the stored data) when OPENWEATHER_KEY is set,
    otherwise Open-Meteo. UV and air quality come from Open-Meteo. Returns None if nothing is reachable."""
    out = None
    key = os.getenv("OPENWEATHER_KEY")
    if key:
        try:
            r = requests.get("https://api.openweathermap.org/data/2.5/weather", timeout=6, params={"lat": LAT, "lon": LON, "units": "metric", "appid": key.strip()})
            r.raise_for_status(); w = r.json(); dt = w["dt"]
            out = {"time": pd.Timestamp(dt, unit="s", tz="UTC"), "temp": w["main"]["temp"], "feels": w["main"].get("feels_like"), "humidity": w["main"]["humidity"],
                   "night": not (w["sys"]["sunrise"] <= dt <= w["sys"]["sunset"]), "precip": (w.get("rain") or {}).get("1h", 0.0), "cloud": (w.get("clouds") or {}).get("all"),
                   "wind": w["wind"]["speed"], "code": _owm_code(w["weather"][0]["id"]), "uv": None, "aqi": None, "pm25": None, "source": "OpenWeather"}
        except Exception as e:
            print("WARNING web: OpenWeather unavailable:", e, flush=True)
    try:
        w = requests.get("https://api.open-meteo.com/v1/forecast", timeout=6, params={
            "latitude": LAT, "longitude": LON, "timezone": "Asia/Karachi", "wind_speed_unit": "ms",
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,is_day,precipitation,cloud_cover,wind_speed_10m,weather_code,uv_index"})
        w.raise_for_status(); c = w.json()["current"]
        om = {"time": pd.Timestamp(c["time"]).tz_localize("Asia/Karachi").tz_convert("UTC"), "temp": c.get("temperature_2m"), "feels": c.get("apparent_temperature"),
              "humidity": c.get("relative_humidity_2m"), "night": c.get("is_day") == 0, "precip": c.get("precipitation"),
              "cloud": c.get("cloud_cover"), "wind": c.get("wind_speed_10m"), "code": c.get("weather_code"), "uv": c.get("uv_index"),
              "aqi": None, "pm25": None, "source": "Open-Meteo"}
        out = {**om, **{k: v for k, v in out.items() if k != "uv" and v is not None}, "uv": om["uv"]} if out else om
        try:
            a = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=6, params={
                "latitude": LAT, "longitude": LON, "timezone": "Asia/Karachi", "current": "us_aqi,pm2_5"})
            a.raise_for_status(); ac = a.json()["current"]
            out["aqi"], out["pm25"] = ac.get("us_aqi"), ac.get("pm2_5")
        except Exception:
            pass
    except Exception as e:
        print("WARNING web: Open-Meteo unavailable:", e, flush=True)
    return out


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
        print("WARNING web: history fill unavailable:", e, flush=True)
        return pd.DataFrame()


STORE = Store()
