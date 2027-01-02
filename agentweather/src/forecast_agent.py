import glob
import json
import os
import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import rain_model as rm
from registry_utils import best_model

TARGET_BASE = {"target_aqi": "aqi", "target_temp": "temp_owm", "target_humidity": "humidity_owm", "target_uv": "uv_index",
               "target_wind_speed": "wind_speed", "target_wind_u": "wind_u", "target_wind_v": "wind_v"}
METRIC_OF = {"target_aqi": "aqi", "target_temp": "temperature_c", "target_humidity": "humidity_pct", "target_uv": "uv_index", "target_wind_speed": "wind_speed_ms"}
RAIN_COLS = ["temp_owm", "humidity_owm", "pressure", "wind_speed", "clouds", "precip_mm"]

def load_bundle(mr, name, metric=None, direction=None, rain=None):
    """Download the registered model with the best improvement over the simple guess and load it. Returns {'error': ...} instead of raising."""
    try:
        rain = (name == "aw_rain_probability") if rain is None else rain
        m = best_model(mr, name, rain); path = m.download(); tm = m.training_metrics or {}
        meta_file = glob.glob(os.path.join(path, "**", "meta.json"), recursive=True)[0]; d = os.path.dirname(meta_file)
        meta = json.load(open(meta_file)); fam = meta["family"]
        if fam in ("classical_ml", "rain"): obj = joblib.load(os.path.join(d, "model.joblib"))
        elif fam == "statistical": obj = meta["sarimax"]
        elif fam == "baseline": obj = None
        else:
            import torch; obj = torch.load(os.path.join(d, "lstm.pt"), weights_only=False)
        return {"meta": meta, "obj": obj, "version": int(m.version), "gain": tm.get("brier_skill" if rain else "rmse_gain_vs_naive")}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

def predict_one(b, hist, target):
    meta, obj, fam = b["meta"], b["obj"], b["meta"]["family"]
    if fam == "classical_ml": return float(obj.predict(hist[meta["features"]].iloc[[-1]])[0])
    if fam == "statistical":
        y = hist[meta["base_column"]].astype(float).asfreq("h")
        res = SARIMAX(y, order=tuple(obj["order"]), seasonal_order=tuple(obj["seasonal_order"]), trend=obj["trend"]).smooth(pd.Series(obj["params"]))
        return float(res.forecast(24).iloc[-1])
    import torch
    from train_models import Net
    net = Net(len(obj["seq_cols"]), len(obj["targets"]), obj["hidden"]); net.load_state_dict(obj["state_dict"]); net.eval()
    x = (hist[obj["seq_cols"]].to_numpy(float)[-obj["lookback"]:] - obj["x_mean"]) / obj["x_std"]
    with torch.no_grad(): out = net(torch.tensor(x[None], dtype=torch.float32)).numpy()[0] * obj["y_std"] + obj["y_mean"]
    return float(out[obj["targets"].index(target)])

def _batch(b, hist, target, n):
    """24h-ahead forecasts from each of the last n origins (one per hour), so every hour of the next 24 h is covered."""
    base = TARGET_BASE[target]; naive = hist[base].iloc[-n:].astype(float).to_numpy()
    if "error" in b: return naive, f"naive_fallback ({b['error'][:70]})"
    if b["meta"]["family"] == "baseline": return naive, f"naive_24h (v{b['version']}: no trained model beat it in validation)"
    if b["gain"] is not None and b["gain"] <= 0: return naive, f"naive_24h ({b['meta']['model']} v{b['version']} does not beat naive)"
    src = f"{b['meta']['model']} v{b['version']}"
    try:
        meta = b["meta"]
        if meta["family"] == "classical_ml":
            return np.asarray(b["obj"].predict(hist[meta["features"]].iloc[-n:]), float), src
        return np.array([predict_one(b, hist.iloc[:len(hist) - n + 1 + j], target) for j in range(n)], float), src
    except Exception as e:
        return naive, f"naive_fallback ({type(e).__name__}: {str(e)[:70]})"

def _rain_batch(b, hist, n):
    err = b["error"][:70] if "error" in b else ""
    if not err and b.get("gain") is not None and b["gain"] <= 0: err = f"rain model v{b['version']} does not beat the simple baseline"
    if not err:
        try:
            rf = rm.rain_features(hist[RAIN_COLS]); o = b["obj"]
            p = o["model"].predict_proba(rf[o["features"]].iloc[-n:])[:, 1]
            return p, p * o["mean_rain_mm"], f"random_forest v{b['version']}"
        except Exception as e: err = f"{type(e).__name__}: {str(e)[:70]}"
    p = (hist["precip_mm"] > 0.1).rolling(24, min_periods=1).mean().iloc[-n:].to_numpy(float)
    return p, hist["precip_mm"].rolling(24, min_periods=1).mean().iloc[-n:].to_numpy(float), f"recent_frequency_fallback ({err})"

def run_forecast(mr, hist, n=24):
    """Forecasts for every hour of the next 24 h (path) plus the newest one (forecast). Every metric has a fallback, so this never raises."""
    n = min(n, len(hist)); origins = hist.index[-n:]
    raw, src = {}, {}
    for t in TARGET_BASE:
        raw[t], s = _batch(load_bundle(mr, f"aw_{t}"), hist, t, n)
        if t in METRIC_OF: src[METRIC_OF[t]] = s
    src["wind_direction_deg"] = "from wind_u/wind_v forecasts"
    p, mm, s = _rain_batch(load_bundle(mr, "aw_rain_probability", rain=True), hist, n)
    src["rain_probability"] = src["precip_mm"] = s
    path = []
    for j, o in enumerate(origins):
        f = {m: float(raw[t][j]) for t, m in METRIC_OF.items()}
        f["wind_direction_deg"] = float(np.degrees(np.arctan2(-raw["target_wind_u"][j], -raw["target_wind_v"][j])) % 360)
        f["rain_probability"], f["precip_mm"] = float(p[j]), float(mm[j])
        f["aqi"], f["humidity_pct"], f["uv_index"], f["wind_speed_ms"] = max(f["aqi"], 0), min(max(f["humidity_pct"], 0), 100), max(f["uv_index"], 0), max(f["wind_speed_ms"], 0)
        f["rain_probability"], f["precip_mm"] = min(max(f["rain_probability"], 0), 1), max(f["precip_mm"], 0)
        path.append({"issued_at": o, "target_time": o + pd.Timedelta(hours=24), "forecast": {k: round(float(v), 4) for k, v in f.items()}})
    last = path[-1]
    return {"issued_at": last["issued_at"], "target_time": last["target_time"], "forecast": last["forecast"], "sources": src, "path": path}
