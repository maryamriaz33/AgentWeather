import glob
import json
import os
import tempfile
import joblib
import numpy as np
import torch
from hops import get_project
import rain_model as rm
from registry_utils import best_model
import train_models as tm

def save_artifact(path, meta, family=None, art=None):
    """Write a model folder: meta.json plus the model file(s) for its family."""
    os.makedirs(path, exist_ok=True)
    if family == "statistical": meta = {**meta, "sarimax": art}
    elif family == "classical_ml": joblib.dump(art, os.path.join(path, "model.joblib"))
    elif family == "deep_learning": torch.save(art, os.path.join(path, "lstm.pt"))
    elif family == "rain": joblib.dump(art, os.path.join(path, "model.joblib"))
    with open(os.path.join(path, "meta.json"), "w") as f: json.dump(meta, f, indent=2)

def rescore(m, va, target, base):
    """Score a registered classical model on the NEW validation rows, so old and new are compared on identical data. None if not possible."""
    try:
        path = m.download(); mf = glob.glob(os.path.join(path, "**", "meta.json"), recursive=True)[0]; d = os.path.dirname(mf)
        meta = json.load(open(mf))
        if meta.get("family") != "classical_ml": return None
        p = joblib.load(os.path.join(d, "model.joblib")).predict(va[meta["features"]])
        s, nv = tm.tc.scores(va[target], p), tm.tc.scores(va[target], va[base])
        return {**s, "naive_rmse": nv["rmse"], "naive_mae": nv["mae"], "gain": 100 * (1 - s["rmse"] / nv["rmse"]), "dir": d}
    except Exception as e:
        print(f"[note] could not re-score {getattr(m, 'name', '')} on the new validation rows: {e}"); return None

def register(mr, name, metrics, key, description, path, rain=False, margin=0.5, cur=None, champion=None):
    """Replace the registered model only if the new one is better. 'Better' means a higher % improvement over the simple baseline.
    The current model is re-scored on the new validation rows when possible (cur), otherwise its stored value from its own run is used."""
    metrics = {k: float(v) for k, v in metrics.items() if v is not None and np.isfinite(v)}
    new = metrics[key]
    if cur is None:
        try: champion = champion or best_model(mr, name, rain); cur = float(champion.training_metrics[key])
        except Exception: cur = None
    if cur is not None and not new > cur + margin:
        print(f"[keep]       {name}: new {key} {new:.2f}% is not better than current {cur:.2f}% (margin {margin} points)"); return False
    mr.python.create_model(name=name, metrics=metrics, description=description).save(path)
    print(f"[registered] {name}: {key} {new:.2f}%" + ("" if cur is None else f" (previous {cur:.2f}%)")); return True

def run(project=None):
    project = project or get_project(); mr = project.get_model_registry()
    res, best, arts, feats, info, va = tm.evaluate()
    for _, r in best.iterrows():
        t = r["target"]; naive = res[(res["target"] == t) & (res["model"] == "naive_24h")].iloc[0]
        if r["beats_naive"]:
            m, fam = r["best_trained_model"], r["best_trained_family"]; row = res[(res["target"] == t) & (res["model"] == m)].iloc[0]
            gain, art, desc = float(row["rmse_gain_vs_naive_%"]), arts[(t, m)], f"{m} ({fam}) 24h-ahead forecast for {t}"
        else:
            m, fam, row, gain, art = "naive_24h", "baseline", naive, 0.0, None
            desc = f"naive_24h (baseline) 24h-ahead forecast for {t}: no trained model beat it (best was {r['best_trained_model']} at {r['best_trained_gain_%']:.1f}%)"
        metrics = {"rmse": row["rmse"], "mae": row["mae"], "r2": row["r2"], "rmse_gain_vs_naive": gain, "naive_rmse": naive["rmse"], "naive_mae": naive["mae"], **info}
        name = f"aw_{t}"
        try: champ = best_model(mr, name)
        except Exception: champ = None
        rs = rescore(champ, va, t, tm.TARGETS[t]) if champ is not None else None
        with tempfile.TemporaryDirectory() as d:
            save_artifact(d, {"target": t, "model": m, "family": fam, "base_column": tm.TARGETS[t], "features": feats}, fam, art)
            done = register(mr, name, metrics, "rmse_gain_vs_naive", desc, d, cur=rs["gain"] if rs else None, champion=champ)
        if not done and rs and "val_rows" not in (champ.training_metrics or {}):
            # the kept model was registered before validation windows were stored: record its score on today's window (same files, new metrics)
            mr.python.create_model(name=name, description=str(getattr(champ, "description", "") or desc), metrics={
                "rmse": rs["rmse"], "mae": rs["mae"], "r2": rs["r2"], "rmse_gain_vs_naive": rs["gain"], "naive_rmse": rs["naive_rmse"], "naive_mae": rs["naive_mae"], **info}).save(rs["dir"])
            print(f"[refreshed]  {name}: validation window recorded for the kept model (gain {rs['gain']:.2f}%)")

    clf, rfeats, amt, rres, rinfo = rm.run()
    row = rres[(rres["target"] == "rain_probability") & (rres["model"] == "random_forest")].iloc[0]
    metrics = {**{k: row[k] for k in ["brier", "auc", "pr_auc", "rmse", "mae", "r2"]}, **rinfo}
    with tempfile.TemporaryDirectory() as d:
        save_artifact(d, {"target": "rain_probability", "model": "random_forest", "family": "rain", "features": rfeats, "mean_rain_mm": amt},
                      "rain", {"model": clf, "features": rfeats, "mean_rain_mm": amt})
        register(mr, "aw_rain_probability", metrics, "brier_skill",
                 "random_forest (rain) probability of >0.1 mm rain 24h ahead, validated on the Open-Meteo archive against the better of the simple guess and climatology", d, rain=True)

if __name__ == "__main__":
    run()