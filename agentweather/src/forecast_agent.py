import glob
import json
import os
import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import rain_model as rm

TARGET_BASE = {"target_aqi": "aqi", "target_temp": "temp_owm", "target_humidity": "humidity_owm", "target_uv": "uv_index",
               "target_wind_speed": "wind_speed", "target_wind_u": "wind_u", "target_wind_v": "wind_v"}
METRIC_OF = {"target_aqi": "aqi", "target_temp": "temperature_c", "target_humidity": "humidity_pct", "target_uv": "uv_index", "target_wind_speed": "wind_speed_ms"}
RAIN_COLS = ["temp_owm", "humidity_owm", "pressure", "wind_speed", "clouds", "precip_mm"]

def load_bundle(mr, name, metric="rmse", direction="min"):
    """Download the current best registered model and load it. Returns {'error': ...} instead of raising."""
    try:
        m = mr.get_best_model(name, metric, direction); path = m.download()
        meta_file = glob.glob(os.path.join(path, "**", "meta.json"), recursive=True)[0]; d = os.path.dirname(meta_file)
        meta = json.load(open(meta_file)); fam = meta["family"]
        if fam in ("classical_ml", "rain"): obj = joblib.load(os.path.join(d, "model.joblib"))
        elif fam == "statistical": obj = meta["sarimax"]
        else:
            import torch; obj = torch.load(os.path.join(d, "lstm.pt"), weights_only=False)
        return {"meta": meta, "obj": obj, "version": int(m.version), "gain": (m.training_metrics or {}).get("rmse_gain_vs_naive")}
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

def forecast_target(b, hist, target):
    base = TARGET_BASE[target]; naive = float(hist[base].iloc[-1])
    if "error" in b: return naive, f"naive_fallback ({b['error'][:70]})"
    if b["gain"] is not None and b["gain"] < 0: return naive, f"naive_24h ({b['meta']['model']} v{b['version']} does not beat naive)"
    try: return predict_one(b, hist, target), f"{b['meta']['model']} v{b['version']}"
    except Exception as e: return naive, f"naive_fallback ({type(e).__name__}: {str(e)[:70]})"

def forecast_rain(b, hist):
    if "error" not in b:
        try:
            rf = rm.rain_features(hist[RAIN_COLS]); o = b["obj"]
            p = float(o["model"].predict_proba(rf[o["features"]].iloc[[-1]])[0, 1])
            return p, p * o["mean_rain_mm"], f"random_forest v{b['version']}"
        except Exception as e: err = f"{type(e).__name__}: {str(e)[:70]}"
    else: err = b["error"][:70]
    p = float((hist["precip_mm"].tail(24) > 0.1).mean())
    return p, float(hist["precip_mm"].tail(24).mean()), f"recent_frequency_fallback ({err})"

def run_forecast(mr, hist):
    """24h-ahead forecast of all six metrics from the newest feature row. Every metric has a fallback, so this never raises."""
    issued = hist.index[-1]; f, src, raw = {}, {}, {}
    for t in TARGET_BASE:
        raw[t], s = forecast_target(load_bundle(mr, f"aw_{t}"), hist, t)
        if t in METRIC_OF: f[METRIC_OF[t]], src[METRIC_OF[t]] = raw[t], s
    f["wind_direction_deg"] = float(np.degrees(np.arctan2(-raw["target_wind_u"], -raw["target_wind_v"])) % 360)
    src["wind_direction_deg"] = "from wind_u/wind_v forecasts"
    p, mm, s = forecast_rain(load_bundle(mr, "aw_rain_probability", "brier", "min"), hist)
    f["rain_probability"], f["precip_mm"], src["rain_probability"], src["precip_mm"] = p, mm, s, s
    f["aqi"], f["humidity_pct"], f["uv_index"], f["wind_speed_ms"] = max(f["aqi"], 0), min(max(f["humidity_pct"], 0), 100), max(f["uv_index"], 0), max(f["wind_speed_ms"], 0)
    f["rain_probability"], f["precip_mm"] = min(max(f["rain_probability"], 0), 1), max(f["precip_mm"], 0)
    return {"issued_at": issued, "target_time": issued + pd.Timedelta(hours=24), "forecast": {k: round(float(v), 4) for k, v in f.items()}, "sources": src}