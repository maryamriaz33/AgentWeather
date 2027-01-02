import json, math, os
import numpy as np
import pandas as pd
import requests
from scipy.stats import ks_2samp
import pairs
from registry_utils import best_model

MONITORED = ["aqi", "pm25", "pm10", "no2", "o3", "temp_owm", "humidity_owm", "pressure", "wind_speed", "uv_index", "clouds"]
RECENT_H = 168                  # "live" window: the last 7 days
MIN_REF, MIN_CUR, MIN_FEAT_REF, MIN_FEAT_CUR = 200, 100, 100, 72      # rows needed before a data-drift verdict is given
PSI_T, KS_P = 0.25, 0.01        # a feature drifts when PSI >= its threshold AND the KS test p < 0.01
NOISE_Q = 0.95                  # PSI between ordinary 7-day blocks of the reference period: 95th percentile = the noise floor of that feature
MODEL_WINDOW_H, MIN_POINTS = 72, 24      # model drift uses the last 72 h and needs at least 24 forecasts that were checked against real readings
RATIO_RMSE, RATIO_MAE, WATCH = 1.5, 1.3, 1.25
RAIN_WINDOW_H, RAIN_MIN_PAIRS, RAIN_MIN_EVENTS = 168, 48, 5
PERSIST = 3                     # drift must be seen in this many consecutive hourly checks before retraining is triggered
COOLDOWN_H = 24
# forecast metric -> (observed column, registered model)
MODEL_MAP = {"aqi": ("aqi", "aw_target_aqi"), "temperature_c": ("temp_owm", "aw_target_temp"), "humidity_pct": ("humidity_owm", "aw_target_humidity"),
             "uv_index": ("uv_index", "aw_target_uv"), "wind_speed_ms": ("wind_speed", "aw_target_wind_speed")}

def psi(ref, cur, bins=10):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))

def noise_floor(ref, n_cur=RECENT_H, step=24, q=NOISE_Q, min_windows=6):
    """How large PSI gets for a feature when nothing is wrong: every 7-day block of the reference period against the rest of it."""
    ref = np.asarray(ref, float); vals = []
    for s in range(0, len(ref) - n_cur + 1, step):
        rest = np.concatenate([ref[:s], ref[s + n_cur:]])
        if len(rest) >= MIN_FEAT_REF:
            vals.append(psi(rest, ref[s:s + n_cur]))
    return (round(float(np.quantile(vals, q)), 3), len(vals)) if len(vals) >= min_windows else (None, len(vals))

def data_drift(full, ref_end=None):
    """Live features (last 7 days) against the training features (rows up to the end of the registered models' training period)."""
    cols = [c for c in MONITORED if c in full.columns]
    cur = full.iloc[-RECENT_H:]
    ref = full[full.index < cur.index[0]] if len(full) > RECENT_H else full.iloc[:0]
    note = ""
    if ref_end is not None:
        tr = ref[ref.index <= ref_end]
        if len(tr) >= MIN_REF: ref = tr
        else: note = "training period too short, all older rows used as reference"
    meta = {"ref_n": int(len(ref)), "cur_n": int(len(cur)), "ref_end": str(ref.index[-1]) if len(ref) else None, "cur_start": str(cur.index[0]) if len(cur) else None}
    if len(ref) < MIN_REF or len(cur) < MIN_CUR or not cols:
        return {"status": "insufficient_data", "flag": False, "drifted": [], "max_psi": 0.0, "stats": {}, "meta": meta, "need": 0,
                "note": f"needs at least {MIN_REF} reference rows and {MIN_CUR} live rows (have {len(ref)} and {len(cur)})"}
    stats, drifted, skipped = {}, [], []
    for c in cols:
        a, b = ref[c].dropna(), cur[c].dropna()
        if len(a) < MIN_FEAT_REF or len(b) < MIN_FEAT_CUR:
            skipped.append(c); continue
        p, k = psi(a, b), ks_2samp(a, b); nf, nw = noise_floor(a.to_numpy())
        thr = max(PSI_T, nf or 0.0)
        hit = bool(p >= thr and k.pvalue < KS_P)
        stats[c] = {"psi": round(p, 3), "threshold": round(thr, 3), "noise_floor": nf, "ks_p": float(k.pvalue), "ks_stat": round(float(k.statistic), 3),
                    "shift_sd": round(float((b.mean() - a.mean()) / (a.std() or 1.0)), 2), "drifted": hit, "n_ref": int(len(a)), "n_cur": int(len(b))}
        if hit: drifted.append(c)
    if not stats:
        return {"status": "insufficient_data", "flag": False, "drifted": [], "max_psi": 0.0, "stats": {}, "meta": meta, "need": 0, "note": "no feature has enough readings"}
    need = max(3, math.ceil(0.3 * len(stats)))
    return {"status": "drift" if len(drifted) >= need else "normal", "flag": len(drifted) >= need, "drifted": drifted, "need": need,
            "max_psi": max(s["psi"] for s in stats.values()), "stats": stats, "meta": meta,
            "note": "; ".join(x for x in [note, ("not enough readings for: " + ", ".join(skipped)) if skipped else ""] if x)}

def _level(p, v):
    """One metric: compare the recent error with the validation error."""
    out = {"points": int(len(p)), "needed": MIN_POINTS}
    if not v or not v.get("rmse") or v["rmse"] <= 1e-9:
        return {**out, "status": "no_validation", "drifted": False, "note": "no validation error stored for this model"}
    out.update(valid_rmse=round(v["rmse"], 4), valid_mae=round(v["mae"], 4) if v.get("mae") else None, baseline=bool(v.get("baseline")))
    w = pairs.window(p, MODEL_WINDOW_H)
    out["points"] = int(len(w))
    if len(w) < MIN_POINTS:
        return {**out, "status": "insufficient_data", "drifted": False, "note": f"{len(w)} of {MIN_POINTS} forecasts checked so far"}
    s = pairs.stats(w); rr = s["rmse"] / v["rmse"]; mr_ = s["mae"] / v["mae"] if v.get("mae") else None
    nr = s["naive_rmse"] / v["naive_rmse"] if v.get("naive_rmse") else None
    strong = rr >= RATIO_RMSE and (mr_ is None or mr_ >= RATIO_MAE)
    note = ""
    if strong and (v.get("baseline") or (nr is not None and nr >= RATIO_RMSE)):
        status = "watch"; note = "the simple guess got worse by a similar amount, so the weather is harder to predict; not a model fault" if not v.get("baseline") else "this metric uses the simple guess, there is no model to retrain"
    elif strong: status = "drift"
    elif rr >= WATCH: status = "watch"
    else: status = "stable"
    out.update(status=status, drifted=status == "drift", note=note, recent_rmse=round(s["rmse"], 4), recent_mae=round(s["mae"], 4), ratio=round(rr, 2),
               mae_ratio=round(mr_, 2) if mr_ is not None else None, naive_recent_rmse=round(s["naive_rmse"], 4), naive_ratio=round(nr, 2) if nr is not None else None,
               windows={str(h): {k: round(x, 4) if isinstance(x, float) else x for k, x in pairs.stats(pairs.window(p, h)).items()} for h in (24, 72, 168) if len(pairs.window(p, h))})
    return out

def _rain_level(p, v):
    out = {"points": int(len(p)), "needed": RAIN_MIN_PAIRS, "events": 0}
    if not v or not v.get("brier"):
        return {**out, "status": "no_validation", "drifted": False, "note": "no validation Brier score stored"}
    w = pairs.window(p, RAIN_WINDOW_H); out["points"] = int(len(w)); out["events"] = int(w["actual"].sum()) if len(w) else 0
    out["valid_brier"] = round(v["brier"], 4)
    if len(w) < RAIN_MIN_PAIRS or out["events"] < RAIN_MIN_EVENTS:
        return {**out, "status": "insufficient_data", "drifted": False, "note": f"{len(w)} forecasts and {out['events']} rainy hours checked, needs {RAIN_MIN_PAIRS} and {RAIN_MIN_EVENTS}"}
    s = pairs.brier_stats(w, v.get("base_rate")); ratio = s["brier"] / v["brier"]
    worse_than_const = s["clim_brier"] is None or s["brier"] > s["clim_brier"]
    status = "drift" if (ratio >= RATIO_RMSE and worse_than_const) else ("watch" if ratio >= WATCH else "stable")
    return {**out, "status": status, "drifted": status == "drift", "note": "", "recent_brier": round(s["brier"], 4), "ratio": round(ratio, 2), "naive_recent_brier": round(s["naive_brier"], 4)}

def model_drift(led, full, valid):
    """Rolling error of forecasts that have been checked against real readings, against the error seen in validation.
    led: normalised ledger (pairs.norm_ledger). valid: {metric: {rmse, mae, naive_rmse, baseline}} plus 'rain_probability'."""
    details = {}
    for metric in MODEL_MAP:
        p = pairs.pair_table(led, full, metric)
        details[metric] = {**_level(p, valid.get(metric)), "coverage": pairs.coverage(led, full, metric)}
    rp = pairs.rain_pair_table(led, full)
    details["rain_probability"] = _rain_level(rp, valid.get("rain_probability"))
    st = [d["status"] for d in details.values()]
    flag = any(d.get("drifted") for d in details.values())
    status = "drift" if flag else ("normal" if any(s in ("stable", "watch") for s in st) else "insufficient_data")
    if status == "normal" and not flag and all(s in ("insufficient_data", "no_validation") for s in st): status = "insufficient_data"
    return {"status": status, "flag": flag, "details": details,
            "note": "" if status != "insufficient_data" else "waiting for forecasts to be checked against real readings"}

def _naive_from_gain(tm):
    if tm.get("naive_rmse"): return float(tm["naive_rmse"])
    g = tm.get("rmse_gain_vs_naive")
    return float(tm["rmse"] / (1 - g / 100)) if g is not None and tm.get("rmse") and g < 99 else None

def validation_errors(mr):
    """Validation error of the model version that is actually used (best improvement over the simple guess), read from the registry."""
    out, train_end = {}, None
    for metric, (_, name) in MODEL_MAP.items():
        try:
            m = best_model(mr, name); tm = {k: float(v) for k, v in (m.training_metrics or {}).items() if isinstance(v, (int, float))}
            out[metric] = {"rmse": tm.get("rmse"), "mae": tm.get("mae"), "naive_rmse": _naive_from_gain(tm), "version": int(m.version),
                           "baseline": str(getattr(m, "description", "") or "").startswith("naive_24h") or tm.get("rmse_gain_vs_naive") == 0.0}
            if tm.get("train_end_ts") and train_end is None: train_end = pd.Timestamp(tm["train_end_ts"], unit="s", tz="UTC")
        except Exception as e:
            print(f"WARNING drift: no validation error for {name}: {e}")
    try:
        m = best_model(mr, "aw_rain_probability", rain=True); tm = {k: float(v) for k, v in (m.training_metrics or {}).items() if isinstance(v, (int, float))}
        out["rain_probability"] = {"brier": tm.get("brier"), "base_rate": tm.get("base_rate"), "version": int(m.version)}
    except Exception as e:
        print(f"WARNING drift: no validation Brier score: {e}")
    return out, train_end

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

def _confirmed(flag_now, history, key):
    """History = earlier checks, newest first. Drift counts only when it was also seen in the previous PERSIST-1 checks."""
    prev = [bool(h.get(key)) for h in (history or [])[:PERSIST - 1]]
    streak = 1 + next((i for i, x in enumerate(prev + [False]) if not x), len(prev)) if flag_now else 0
    return bool(flag_now and len(prev) >= PERSIST - 1 and all(prev)), streak

def run_drift(full, ledger, mr, issued_at, last_trigger=None, history=None):
    try:
        valid, ref_end = validation_errors(mr)
    except Exception as e:
        valid, ref_end = {}, None; print("WARNING drift: registry:", e)
    dd = data_drift(full, ref_end)
    try:
        md = model_drift(pairs.norm_ledger(ledger), full, valid) if ledger is not None else \
             {"status": "insufficient_data", "flag": False, "details": {}, "note": "no forecast ledger"}
    except Exception as e:
        md = {"status": "insufficient_data", "flag": False, "details": {}, "note": f"error: {e}"[:200]}
    cd, sd = _confirmed(dd["flag"], history, "data_drift"); cm, sm = _confirmed(md["flag"], history, "model_drift")
    reasons = []
    if cd: reasons.append("data drift: " + ", ".join(dd["drifted"]))
    if cm: reasons.append("model drift: " + ", ".join(k for k, v in md["details"].items() if v.get("drifted")))
    row = {"data_drift": bool(dd["flag"]), "n_drifted": len(dd["drifted"]), "drifted_features": ",".join(dd["drifted"]),
           "max_psi": float(dd["max_psi"]), "model_drift": bool(md["flag"]),
           "details": json.dumps({"data": dd["stats"], "model": md["details"], "meta": dd["meta"],
                                  "status": {"data": dd["status"], "model": md["status"]}, "confirmed": {"data": cd, "model": cm},
                                  "thresholds": {"psi": PSI_T, "ks_p": KS_P, "ratio_rmse": RATIO_RMSE, "ratio_mae": RATIO_MAE, "persist": PERSIST, "min_points": MIN_POINTS},
                                  "notes": [dd["note"], md["note"]]}, default=str),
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
    elif dd["flag"] or md["flag"]:
        row["action"] = f"watching: drift seen, retraining needs {PERSIST} checks in a row ({max(sd, sm)} so far)"
    elif dd["status"] == "insufficient_data" and md["status"] == "insufficient_data":
        row["action"] = "no action: not enough data yet for either check"
    elif dd["status"] == "insufficient_data":
        row["action"] = "no action: not enough data yet for the data drift check"
    elif md["status"] == "insufficient_data":
        row["action"] = "no action: waiting for forecasts to be checked against real readings"
    return row