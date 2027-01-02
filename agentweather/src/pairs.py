"""Forecast/observation pairs. Used by the Drift Agent and the dashboard, so both always judge the same data.
A forecast stored in the ledger for target hour T is paired with the value observed at T, and with the 'simple guess'
(the value observed 24 h before T, which is what the models are tested against)."""
import numpy as np
import pandas as pd

OBS = {"aqi": "aqi", "temperature_c": "temp_owm", "humidity_pct": "humidity_owm", "uv_index": "uv_index", "wind_speed_ms": "wind_speed"}
RAIN_MM = 0.1

def _c(df, options):
    return next((c for c in options if c in df.columns), None)

def norm_ledger(ledger):
    empty = pd.DataFrame(columns=["metric", "value", "target_time", "issued_at", "source"])
    if ledger is None or len(ledger) == 0:
        return empty
    mc, vc, sc = _c(ledger, ["metric", "target", "name", "variable"]), _c(ledger, ["value", "forecast", "prediction", "yhat"]), _c(ledger, ["source", "model", "method"])
    if not (mc and vc and "target_time" in ledger.columns):
        return empty
    tt = pd.to_datetime(ledger["target_time"], utc=True)
    d = pd.DataFrame({"metric": ledger[mc], "value": pd.to_numeric(ledger[vc], errors="coerce"), "target_time": tt})
    d["issued_at"] = pd.to_datetime(ledger["issued_at"], utc=True) if "issued_at" in ledger.columns else tt - pd.Timedelta(hours=24)
    d["source"] = ledger[sc] if sc else ""
    d = d.dropna(subset=["value"]).sort_values("issued_at")
    return d.drop_duplicates(["metric", "target_time"], keep="last").reset_index(drop=True)

def pair_table(led, full, metric):
    """Index = target hour. Columns: forecast, actual, naive. Only hours where the real reading exists are kept."""
    col = OBS.get(metric)
    if col is None or led is None or led.empty or full.empty or col not in full.columns:
        return pd.DataFrame(columns=["forecast", "actual", "naive"], dtype=float)
    d = led[led["metric"] == metric].drop_duplicates("target_time", keep="last").set_index("target_time")[["value"]].rename(columns={"value": "forecast"}).sort_index()
    obs = full[col].astype(float)
    d["actual"] = obs.reindex(d.index).to_numpy()
    d["naive"] = obs.reindex(d.index - pd.Timedelta(hours=24)).to_numpy()
    return d.dropna()

def coverage(led, full, metric):
    """How many stored forecasts are already due, and how many could be matched with a real reading."""
    col = OBS.get(metric)
    if col is None or led is None or led.empty or full.empty:
        return {"due": 0, "paired": 0, "missing_actual": 0}
    t = led[led["metric"] == metric]["target_time"].drop_duplicates()
    due = t[t <= full.index.max()]
    paired = len(pair_table(led, full, metric))
    return {"due": int(len(due)), "paired": int(paired), "missing_actual": int(max(len(due) - paired, 0))}

def window(p, hours):
    return p[p.index > p.index.max() - pd.Timedelta(hours=hours)] if len(p) else p

def stats(p):
    e, en = p["forecast"] - p["actual"], p["naive"] - p["actual"]
    return {"n": int(len(p)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "naive_rmse": float(np.sqrt(np.mean(en ** 2))), "naive_mae": float(np.mean(np.abs(en)))}

def rolling_series(p, n=24):
    """Rolling RMSE and MAE over the last n matured forecasts."""
    e = p["forecast"] - p["actual"]
    out = pd.DataFrame({"rmse": np.sqrt((e ** 2).rolling(n, min_periods=n).mean()), "mae": e.abs().rolling(n, min_periods=n).mean()})
    return out.dropna()

def rain_pair_table(led, full):
    """Chance-of-rain forecast, whether it really rained (> 0.1 mm), and whether it rained 24 h before (the simple guess)."""
    if led is None or led.empty or full.empty or "precip_mm" not in full.columns:
        return pd.DataFrame(columns=["forecast", "actual", "naive"], dtype=float)
    d = led[led["metric"] == "rain_probability"].drop_duplicates("target_time", keep="last").set_index("target_time")[["value"]].rename(columns={"value": "forecast"}).sort_index()
    d["forecast"] = d["forecast"].clip(0, 1)
    pm = full["precip_mm"].astype(float); rain = (pm > RAIN_MM).astype(float).where(pm.notna())
    d["actual"] = rain.reindex(d.index).to_numpy()
    d["naive"] = rain.reindex(d.index - pd.Timedelta(hours=24)).to_numpy()
    return d.dropna()

def brier_stats(p, base_rate=None):
    """Brier score of the forecast, of the simple guess and (if a long-run rain frequency is known) of a constant climatology guess."""
    b = float(np.mean((p["forecast"] - p["actual"]) ** 2)); bn = float(np.mean((p["naive"] - p["actual"]) ** 2))
    bc = float(np.mean((base_rate - p["actual"]) ** 2)) if base_rate is not None else None
    base = min([x for x in (bn, bc) if x is not None])
    return {"n": int(len(p)), "events": int(p["actual"].sum()), "brier": b, "naive_brier": bn, "clim_brier": bc,
            "skill_pct": float(100 * (1 - b / base)) if base > 0 else None}