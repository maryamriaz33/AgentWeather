import json
import numpy as np
import pandas as pd

TZ = "Asia/Karachi"
# forecast metric -> (label, unit, observed feature column or None, emoji)
METRICS = {
    "aqi": ("Air quality (AQI)", "", "aqi", "😷"),
    "temperature_c": ("Temperature", "°C", "temp_owm", "🌡️"),
    "humidity_pct": ("Humidity", "%", "humidity_owm", "💧"),
    "uv_index": ("UV index", "", "uv_index", "🕶️"),
    "wind_speed_ms": ("Wind speed", "km/h", "wind_speed", "🌬️"),
    "wind_direction_deg": ("Wind direction", "°", None, "🧭"),
    "rain_probability": ("Chance of rain", "%", None, "☔"),
    "precip_mm": ("Rain amount", "mm/h", "precip_mm", "🌧️"),
}
DRIFT_FEATURES = ["aqi", "pm25", "pm10", "no2", "o3", "temp_owm", "humidity_owm", "pressure", "wind_speed", "uv_index", "clouds"]
FRIENDLY = {"aqi": "Air quality (AQI)", "pm25": "PM2.5 dust", "pm10": "PM10 dust", "no2": "Nitrogen dioxide", "o3": "Ozone",
            "temp_owm": "Temperature", "humidity_owm": "Humidity", "pressure": "Pressure", "wind_speed": "Wind speed",
            "uv_index": "UV index", "clouds": "Cloud cover"}
MODEL_LABELS = {"aw_target_aqi": "Air quality (AQI)", "aw_target_temp": "Temperature", "aw_target_humidity": "Humidity",
                "aw_target_uv": "UV index", "aw_target_wind_speed": "Wind speed", "aw_target_wind_u": "Wind east-west part",
                "aw_target_wind_v": "Wind north-south part", "aw_rain_probability": "Chance of rain"}
AQI_BANDS = [(0, 50, "Good", "😊", "#D5F0E0"), (51, 100, "Moderate", "🙂", "#FFF5CC"),
             (101, 150, "Unhealthy for sensitive groups", "😷", "#FFE4C7"), (151, 200, "Unhealthy", "🤒", "#F9CDD3"),
             (201, 300, "Very unhealthy", "🤢", "#E6D3F3"), (301, 500, "Hazardous", "☠️", "#D9C2D9")]
LEVELS = {"moderate": ("", "#FBEFC8"), "high": ("", "#F9DBC0"), "severe": ("", "#F2C4BE")}
SCALE = {"wind_speed_ms": 3.6}          # stored in m/s, shown in km/h

def k(metric):
    return SCALE.get(metric, 1.0)

# ---------------------------------------------------------------- time helpers (Pakistan time, 12-hour clock)
def to_pkt(x):
    x = pd.to_datetime(x, utc=True)
    return x.dt.tz_convert(TZ) if isinstance(x, pd.Series) else x.tz_convert(TZ)

def naive_pkt(x):
    x = to_pkt(x)
    return x.dt.tz_localize(None) if isinstance(x, pd.Series) else x.tz_localize(None)

def t12(ts):
    ts = to_pkt(ts)
    return f"{ts.hour % 12 or 12}:{ts.minute:02d} {'am' if ts.hour < 12 else 'pm'}"

def day(ts):
    ts = to_pkt(ts)
    return f"{ts.strftime('%a')} {ts.day} {ts.strftime('%b')}"

def when(ts):
    return f"{t12(ts)}, {day(ts)}"

def when_series(s):
    return pd.to_datetime(s, utc=True).map(when)

def ago(ts, now):
    m = int((pd.Timestamp(now) - pd.to_datetime(ts, utc=True)).total_seconds() // 60)
    if m < 1: return "just now"
    if m < 60: return f"{m} min ago"
    h = m // 60
    return f"{h} h ago" if h < 48 else f"{h // 24} days ago"

# ---------------------------------------------------------------- icons and categories
def is_night(ts):
    h = to_pkt(ts).hour
    return h >= 19 or h < 6

def aqi_cat(v):
    v = float(v)
    for lo, hi, label, emo, color in AQI_BANDS:
        if v <= hi:
            return label, emo, color
    return AQI_BANDS[-1][2:]

def sky_icon(code=None, night=False, cloud=None, precip=0.0):
    if code is not None:
        c = int(code)
        if c == 0: return "🌙" if night else "☀️"
        if c in (1, 2): return "☁️🌙" if night else "🌤️"
        if c == 3: return "☁️"
        if c in (45, 48): return "🌫️"
        if 51 <= c <= 57 or 80 <= c <= 82: return "🌦️"
        if 61 <= c <= 67: return "🌧️"
        if 71 <= c <= 77 or c in (85, 86): return "❄️"
        if c >= 95: return "⛈️"
    if precip and precip >= 0.5: return "🌧️"
    if cloud is not None:
        if cloud >= 70: return "☁️"
        if cloud >= 30: return "⛅" if not night else "☁️🌙"
    return "🌙" if night else "☀️"

def forecast_icon(fc, target_ts):
    night = is_night(target_ts)
    rp = fc.get("rain_probability") or 0
    rp = rp / 100 if rp > 1 else rp
    if rp >= 0.5 or (fc.get("precip_mm") or 0) >= 2.5: return "🌧️"
    if (fc.get("wind_speed_ms") or 0) >= 10.8: return "💨"
    if (fc.get("aqi") or 0) >= 151: return "🌫️"
    if night: return "🌙"
    return "☀️" if (fc.get("uv_index") or 0) >= 5 else "⛅"

def classify_error(text):
    t = (text or "").lower()
    rules = [("not set", "API key missing in this environment"),
             ("header value", "API key contains a stray space or line break"),
             ("http 401", "API key rejected"),
             ("http 403", "Access blocked by the provider"),
             ("http 404", "Model not available"),
             ("http 429", "Rate limit reached"),
             ("timed out", "Slow response (timeout)"), ("timeout", "Slow response (timeout)"),
             ("unverified numbers", "Report rejected by the number check"),
             ("bad json", "Model returned invalid JSON"),
             ("empty response", "Model returned nothing")]
    return next((label for key, label in rules if key in t), "Other problem")

# ---------------------------------------------------------------- forecast ledger
def _col(df, options):
    return next((c for c in options if c in df.columns), None)

def norm_ledger(ledger):
    empty = pd.DataFrame(columns=["metric", "value", "target_time", "issued_at", "source"])
    if ledger is None or ledger.empty:
        return empty
    mc = _col(ledger, ["metric", "target", "name", "variable"])
    vc = _col(ledger, ["value", "forecast", "prediction", "yhat"])
    sc = _col(ledger, ["source", "model", "method"])
    if not (mc and vc and "target_time" in ledger.columns):
        return empty
    d = pd.DataFrame({"metric": ledger[mc], "value": pd.to_numeric(ledger[vc], errors="coerce"),
                      "target_time": pd.to_datetime(ledger["target_time"], utc=True)})
    d["issued_at"] = pd.to_datetime(ledger["issued_at"], utc=True) if "issued_at" in ledger.columns else d["target_time"] - pd.Timedelta(hours=24)
    d["source"] = ledger[sc] if sc else ""
    d = d.dropna(subset=["value"]).sort_values("issued_at")
    return d.drop_duplicates(["metric", "target_time"], keep="last").reset_index(drop=True)

def latest_forecast(led):
    if led.empty:
        return None, {}, {}
    last = led["issued_at"].max()
    cur = led[led["issued_at"] == last]
    return last, dict(zip(cur["metric"], cur["value"])), dict(zip(cur["metric"], cur["source"]))

def next_24h(led, metric, now):
    d = led[(led["metric"] == metric) & (led["target_time"] > now) & (led["target_time"] <= now + pd.Timedelta(hours=24))]
    return d.sort_values("target_time")

def matured_pairs(led, feats, metric):
    col = METRICS[metric][2]
    if col is None or feats.empty or col not in feats.columns:
        return pd.DataFrame()
    obs = feats[col].rename("actual").to_frame()
    obs["simple_guess"] = feats[col].shift(24)
    d = led[led["metric"] == metric].set_index("target_time")[["value"]].rename(columns={"value": "forecast"})
    out = d.join(obs, how="inner").dropna().sort_index()
    return out if k(metric) == 1.0 else out * k(metric)

def next24_grid(led, metric, now):
    """A value for each of the next 24 hours. Hours with no stored forecast are estimated from the nearest ones."""
    idx = pd.date_range(now + pd.Timedelta(hours=1), periods=24, freq="h", tz="UTC")
    d = led[led["metric"] == metric].drop_duplicates("target_time", keep="last").set_index("target_time")["value"]
    s = d.reindex(idx)
    return s.interpolate(limit_direction="both"), s.isna()

def rain_pairs(led, feats):
    """Chance-of-rain forecasts vs whether it really rained (> 0.1 mm) and vs 'it rained 24 h ago'."""
    if feats.empty or "precip_mm" not in feats.columns:
        return pd.DataFrame()
    obs = (feats["precip_mm"] > 0.1).astype(float).rename("actual").to_frame()
    obs["simple_guess"] = obs["actual"].shift(24)
    d = led[led["metric"] == "rain_probability"].set_index("target_time")[["value"]].rename(columns={"value": "forecast"})
    d["forecast"] = d["forecast"].clip(0, 100).map(lambda v: v / 100 if v > 1 else v)
    return d.join(obs, how="inner").dropna().sort_index()

def accuracy(led, feats, hours=None):
    """Matured forecasts vs observed values and vs the 'same as 24 hours ago' guess.
    verdict: yes / no / same (the system deliberately uses the simple guess) / untestable."""
    rows = []
    for m in ("aqi", "temperature_c", "humidity_pct", "uv_index", "wind_speed_ms"):
        d = matured_pairs(led, feats, m)
        if hours and len(d):
            d = d[d.index > d.index.max() - pd.Timedelta(hours=hours)]
        if len(d) < 5:
            continue
        label = METRICS[m][0]
        srcs = led[led["metric"] == m].sort_values("issued_at")["source"]
        uses_naive = len(srcs) > 0 and str(srcs.iloc[-1]).startswith("naive")
        rmse = float(np.sqrt(np.mean((d["forecast"] - d["actual"]) ** 2)))
        nrmse = float(np.sqrt(np.mean((d["simple_guess"] - d["actual"]) ** 2)))
        gain = round(100 * (nrmse - rmse) / nrmse, 1) if nrmse > 0 else np.nan
        verdict = "same" if uses_naive else ("yes" if gain > 0 else "no")
        rows.append({"metric": label, "key": m, "measure": "RMSE", "forecasts": len(d), "typical_error": round(float(np.mean(np.abs(d["forecast"] - d["actual"]))), 2),
                     "model_error": round(rmse, 3), "simple_guess_error": round(nrmse, 3), "gain_pct": gain, "verdict": verdict})
    r = rain_pairs(led, feats)
    if hours and len(r):
        r = r[r.index > r.index.max() - pd.Timedelta(hours=hours)]
    if len(r) >= 5:
        b, nb = float(np.mean((r["forecast"] - r["actual"]) ** 2)), float(np.mean((r["simple_guess"] - r["actual"]) ** 2))
        testable = r["actual"].sum() + r["simple_guess"].sum() > 0
        gain = round(100 * (nb - b) / nb, 1) if nb > 0 else np.nan
        rows.append({"metric": "Chance of rain", "key": "rain_probability", "measure": "Brier score", "forecasts": len(r),
                     "typical_error": round(float(np.mean(np.abs(r["forecast"] - r["actual"]))), 3), "model_error": round(b, 4),
                     "simple_guess_error": round(nb, 4), "gain_pct": gain, "verdict": ("yes" if gain > 0 else "no") if testable else "untestable"})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- agent logs
def call_stats(calls):
    if calls is None or calls.empty:
        return {"total": 0, "ok": 0, "failed": 0, "success_rate": None, "median_ms": None, "last_ok": None}
    ok = int((calls["status"] == "ok").sum())
    okc = calls[calls["status"] == "ok"]
    return {"total": len(calls), "ok": ok, "failed": len(calls) - ok, "success_rate": round(100 * ok / len(calls), 1),
            "median_ms": int(okc["latency_ms"].median()) if len(okc) else None,
            "last_ok": bool(calls.sort_values("timestamp").iloc[-1]["status"] == "ok")}

def health(stats):
    if not stats["total"]:
        return "info", "No calls in this period"
    if stats["last_ok"] and stats["success_rate"] >= 90:
        return "success", "Healthy: the AI is writing alerts and reports"
    if stats["last_ok"]:
        return "warning", "Working now, with some earlier failures in this period"
    return "error", "The latest AI call failed, standard wording is being used"

def drift_psi(details_json):
    try:
        d = json.loads(details_json)["data"]
        df = pd.DataFrame([{"feature": FRIENDLY.get(k, k), "key": k, "psi": v["psi"]} for k, v in d.items()])
        return df.sort_values("psi", ascending=False)
    except Exception:
        return pd.DataFrame(columns=["feature", "key", "psi"])

def psi_level(v):
    if v >= 0.25: return "big change"
    if v >= 0.10: return "slight change"
    return "stable"