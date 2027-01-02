import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import pairs as P          # the same pairing code the Drift Agent uses, so the dashboard and the agent judge identical data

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
    return P.norm_ledger(ledger)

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
    """Forecasts already checked against real readings: forecast, actual and simple guess (the reading 24 h earlier)."""
    out = P.pair_table(led, feats, metric)
    return out if k(metric) == 1.0 else out * k(metric)

def next24_grid(led, metric, now):
    """A value for each of the next 24 hours. Hours with no stored forecast are estimated from the nearest ones."""
    idx = pd.date_range(now + pd.Timedelta(hours=1), periods=24, freq="h", tz="UTC")
    d = led[led["metric"] == metric].drop_duplicates("target_time", keep="last").set_index("target_time")["value"]
    s = d.reindex(idx)
    return s.interpolate(limit_direction="both"), s.isna()

def _model_row(models, name):
    if models is None or models.empty or "model" not in models.columns: return {}
    r = models[models["model"] == name]
    return r.iloc[0].to_dict() if len(r) else {}

MIN_CHECKED, TIE_PCT = 24, 1.0      # forecasts needed before a verdict; differences smaller than this many % count as "about the same"

def _verdict(gain, n, uses_naive=False):
    if uses_naive: return "same"
    if n < MIN_CHECKED or gain is None or pd.isna(gain): return "collecting"
    return "yes" if gain >= TIE_PCT else ("no" if gain <= -TIE_PCT else "tie")

def accuracy(led, feats, hours=None, models=None):
    """Live check: forecasts already compared with real readings, against the simple guess, on the same rows."""
    rows = []
    for m in ("aqi", "temperature_c", "humidity_pct", "uv_index", "wind_speed_ms"):
        d = matured_pairs(led, feats, m)
        if hours and len(d):
            d = d[d.index > d.index.max() - pd.Timedelta(hours=hours)]
        if len(d) < 1:
            continue
        srcs = led[led["metric"] == m].sort_values("issued_at")["source"]
        uses_naive = len(srcs) > 0 and str(srcs.iloc[-1]).startswith("naive")
        rmse = float(np.sqrt(np.mean((d["forecast"] - d["actual"]) ** 2))); nrmse = float(np.sqrt(np.mean((d["naive"] - d["actual"]) ** 2)))
        gain = 100 * (nrmse - rmse) / nrmse if nrmse > 0 else np.nan
        verdict = _verdict(gain, len(d), uses_naive)
        reg = _model_row(models, MODEL_OF.get(m, ""))
        rows.append({"metric": METRICS[m][0], "key": m, "measure": "RMSE", "forecasts": len(d), "model_error": round(rmse, 3), "simple_guess_error": round(nrmse, 3),
                     "gain_pct": 0.0 if uses_naive else (round(gain, 1) if verdict not in ("collecting",) and pd.notna(gain) else np.nan), "verdict": verdict,
                     "valid_gain_pct": 0.0 if uses_naive else (round(float(reg["rmse_gain_vs_naive"]), 1) if pd.notna(reg.get("rmse_gain_vs_naive", np.nan)) else np.nan)})
    r = P.rain_pair_table(led, feats)
    if hours and len(r):
        r = r[r.index > r.index.max() - pd.Timedelta(hours=hours)]
    if len(r) >= 1:
        reg = _model_row(models, "aw_rain_probability")
        bs = P.brier_stats(r, reg.get("base_rate") if reg else None)
        enough = bs["events"] >= 5 and len(r) >= MIN_CHECKED
        gain = bs["skill_pct"] if (enough and bs["skill_pct"] is not None) else np.nan
        rows.append({"metric": "Chance of rain", "key": "rain_probability", "measure": "Brier score", "forecasts": len(r), "events": bs["events"],
                     "model_error": round(bs["brier"], 4) if enough else np.nan,
                     "simple_guess_error": round(min(x for x in (bs["naive_brier"], bs["clim_brier"]) if x is not None), 4) if enough else np.nan,
                     "gain_pct": round(gain, 1) if pd.notna(gain) else np.nan, "verdict": _verdict(gain, len(r)) if enough else "untestable",
                     "valid_gain_pct": round(float(reg["brier_skill"]), 1) if pd.notna(reg.get("brier_skill", np.nan)) else np.nan})
    return pd.DataFrame(rows)

MODEL_OF = {"aqi": "aw_target_aqi", "temperature_c": "aw_target_temp", "humidity_pct": "aw_target_humidity", "uv_index": "aw_target_uv", "wind_speed_ms": "aw_target_wind_speed"}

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

def parse_details(details_json):
    try:
        d = json.loads(details_json)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}

def drift_status(row):
    """('data', 'model') each one of normal / drift / insufficient_data, from the stored details (older rows: from the flags)."""
    det = parse_details(row.get("details", "{}")); st = det.get("status") or {}
    return (st.get("data") or ("drift" if row.get("data_drift") else "normal"), st.get("model") or ("drift" if row.get("model_drift") else "normal"))

def feature_scores(details_json):
    """One row per monitored feature: PSI, its threshold and noise floor, KS p-value, size of the shift, verdict."""
    d = parse_details(details_json).get("data") or {}
    rows = []
    for key, v in d.items():
        thr = v.get("threshold", 0.25)
        rows.append({"key": key, "Feature": FRIENDLY.get(key, key), "PSI": v.get("psi"), "Drift threshold": thr, "Noise floor": v.get("noise_floor"),
                     "KS p-value": v.get("ks_p"), "Shift (std dev)": v.get("shift_sd"),
                     "Drifted": v.get("drifted", bool(v.get("psi", 0) >= thr and v.get("ks_p", 1) < 0.01))})
    return pd.DataFrame(rows).sort_values("PSI", ascending=False) if rows else pd.DataFrame()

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
