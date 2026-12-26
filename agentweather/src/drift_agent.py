import json, math, os
import numpy as np
import pandas as pd
import requests
from scipy.stats import ks_2samp

MONITORED = ["aqi", "pm25", "pm10", "no2", "o3", "temp_owm", "humidity_owm", "pressure", "wind_speed", "uv_index", "clouds"]
RECENT_H = 168                 # last 7 days = "current" window, everything older = reference
PSI_T, KS_P = 0.25, 0.01       # feature drifts when PSI >= 0.25 AND KS p < 0.01
MIN_REF, MIN_CUR = 200, 100
RATIO, MIN_POINTS = 1.5, 24    # model drift: recent RMSE > 1.5 x validation RMSE with >= 24 matured forecasts
COOLDOWN_H = 24
# forecast metric -> (feature column holding the observed value, registered model name)
MODEL_MAP = {"aqi": ("aqi", "aw_target_aqi"), "humidity_pct": ("humidity_owm", "aw_target_humidity"),
             "uv_index": ("uv_index", "aw_target_uv"), "wind_speed_ms": ("wind_speed", "aw_target_wind_speed")}
# temperature is excluded on purpose: the naive forecast is used there, so there is no trained model to drift.

def psi(ref, cur, bins=10):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))

def data_drift(full):
    """full: feature DataFrame indexed by UTC timestamp. Compares the last 7 days with everything before."""
    cols = [c for c in MONITORED if c in full.columns]
    cur, ref = full.iloc[-RECENT_H:], full.iloc[:-RECENT_H]
    if len(ref) < MIN_REF or len(cur) < MIN_CUR or not cols:
        return {"status": "skipped", "flag": False, "drifted": [], "max_psi": 0.0, "stats": {},
                "note": f"not enough rows (reference {len(ref)}, current {len(cur)})"}
    stats, drifted = {}, []
    for c in cols:
        a, b = ref[c].dropna(), cur[c].dropna()
        if len(a) < 30 or len(b) < 30:
            continue
        p, k = psi(a, b), ks_2samp(a, b)
        stats[c] = {"psi": round(p, 3), "ks_p": float(k.pvalue)}
        if p >= PSI_T and k.pvalue < KS_P:
            drifted.append(c)
    need = max(3, math.ceil(0.3 * len(stats)))
    return {"status": "ok", "flag": len(drifted) >= need, "drifted": drifted, "need": need,
            "max_psi": max([s["psi"] for s in stats.values()] or [0.0]), "stats": stats, "note": ""}

def _col(df, options):
    return next((c for c in options if c in df.columns), None)

def model_drift(ledger, full, valid_rmse):
    """Recent RMSE of matured ledger forecasts vs the validation RMSE stored in the registry."""
    mc = _col(ledger, ["metric", "target", "name", "variable"])
    vc = _col(ledger, ["value", "forecast", "prediction", "yhat"])
    tc = _col(ledger, ["target_time"])
    if not (mc and vc and tc):
        return {"status": "skipped", "flag": False, "details": {}, "note": f"ledger columns not recognised: {list(ledger.columns)}"}
    led = ledger[[mc, vc, tc]].rename(columns={mc: "metric", vc: "value", tc: "target_time"}).copy()
    led["target_time"] = pd.to_datetime(led["target_time"], utc=True)
    led = led.drop_duplicates(["metric", "target_time"], keep="last")
    led = led[led["target_time"] > full.index[-1] - pd.Timedelta(hours=RECENT_H)]
    details, flag = {}, False
    for metric, (col, _) in MODEL_MAP.items():
        v = valid_rmse.get(metric)
        d = led[led["metric"] == metric].set_index("target_time")
        d = d.join(full[[col]], how="inner").dropna()
        if v is None or len(d) < MIN_POINTS:
            details[metric] = {"status": "skipped", "points": int(len(d))}
            continue
        recent = float(np.sqrt(np.mean((d["value"].astype(float) - d[col].astype(float)) ** 2)))
        drifted = recent > RATIO * v
        flag |= drifted
        details[metric] = {"recent_rmse": round(recent, 3), "valid_rmse": round(float(v), 3),
                           "ratio": round(recent / v, 2), "points": int(len(d)), "drifted": bool(drifted)}
    return {"status": "ok", "flag": flag, "details": details, "note": ""}

def validation_rmse(mr):
    out = {}
    for metric, (_, name) in MODEL_MAP.items():
        try:
            m = mr.get_best_model(name, "rmse", "min")
            out[metric] = float(m.training_metrics["rmse"])
        except Exception as e:
            print(f"WARNING drift: no validation rmse for {name}: {e}")
    return out

def dispatch_enabled():
    return os.getenv("GITHUB_ACTIONS") == "true" or os.getenv("DRIFT_DISPATCH") == "1"

def dispatch_retrain(reason):
    """repository_dispatch -> daily_train.yml (types: train-on-drift). Returns (ok, message)."""
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_DISPATCH_TOKEN")
    repo = os.getenv("GITHUB_REPOSITORY") or os.getenv("GH_REPO")
    if not (token and repo):
        return False, "missing GITHUB_TOKEN/GITHUB_REPOSITORY"
    try:
        r = requests.post(f"https://api.github.com/repos/{repo}/dispatches", timeout=20,
                          headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                          json={"event_type": "train-on-drift", "client_payload": {"reason": reason[:200]}})
        return r.status_code == 204, f"HTTP {r.status_code} {r.text[:150]}"
    except Exception as e:
        return False, str(e)[:200]

def run_drift(full, ledger, mr, issued_at, last_trigger=None):
    dd = data_drift(full)
    try:
        md = model_drift(ledger, full, validation_rmse(mr)) if ledger is not None else \
             {"status": "skipped", "flag": False, "details": {}, "note": "no ledger"}
    except Exception as e:
        md = {"status": "skipped", "flag": False, "details": {}, "note": f"error: {e}"[:200]}
    reasons = []
    if dd["flag"]: reasons.append("data drift: " + ", ".join(dd["drifted"]))
    if md["flag"]: reasons.append("model drift: " + ", ".join(k for k, v in md["details"].items() if v.get("drifted")))
    row = {"data_drift": bool(dd["flag"]), "n_drifted": len(dd["drifted"]), "drifted_features": ",".join(dd["drifted"]),
           "max_psi": float(dd["max_psi"]), "model_drift": bool(md["flag"]),
           "details": json.dumps({"data": dd["stats"], "model": md["details"], "notes": [dd["note"], md["note"]]}, default=str),
           "triggered": False, "action": "none"}
    if reasons:
        now = pd.Timestamp(issued_at)
        if last_trigger is not None and now - last_trigger < pd.Timedelta(hours=COOLDOWN_H):
            row["action"] = "cooldown: retraining already triggered in the last 24h"
        elif not dispatch_enabled():
            row["action"] = "dry-run: would trigger retraining (" + "; ".join(reasons) + ")"
        else:
            ok, msg = dispatch_retrain("; ".join(reasons))
            row["triggered"] = ok
            row["action"] = ("retraining triggered: " if ok else "dispatch failed: ") + msg
    return row