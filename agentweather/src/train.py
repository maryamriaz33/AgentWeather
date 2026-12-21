import backfill
import json
import os
import tempfile
import joblib
import numpy as np
import torch
from hops import get_project
import rain_model as rm
import train_models as tm

def save_artifact(path, meta, family=None, art=None):
    """Write a model folder: meta.json plus the model file(s) for its family."""
    os.makedirs(path, exist_ok=True)
    if family == "statistical": meta = {**meta, "sarimax": art}
    elif family == "classical_ml": joblib.dump(art, os.path.join(path, "model.joblib"))
    elif family == "deep_learning": torch.save(art, os.path.join(path, "lstm.pt"))
    elif family == "rain": joblib.dump(art, os.path.join(path, "model.joblib"))
    with open(os.path.join(path, "meta.json"), "w") as f: json.dump(meta, f, indent=2)

def register(mr, name, metrics, metric, direction, description, path):
    """Replace the registered model only if the new one scores better on validation."""
    metrics = {k: float(v) for k, v in metrics.items() if v is not None and np.isfinite(v)}
    new = metrics[metric]
    try: cur = float(mr.get_best_model(name, metric, direction).training_metrics[metric])
    except Exception: cur = None
    better = cur is None or (new < cur if direction == "min" else new > cur)
    if not better:
        print(f"[keep]       {name}: new {metric} {new:.4f} is not better than current {cur:.4f}"); return False
    mr.python.create_model(name=name, metrics=metrics, description=description).save(path)
    print(f"[registered] {name}: {metric} {new:.4f}" + ("" if cur is None else f" (previous {cur:.4f})")); return True

def run(project=None):
    backfill.run()
    project = project or get_project(); mr = project.get_model_registry()
    res, best, arts, feats = tm.evaluate()
    for _, r in best.iterrows():
        t, m, fam = r["target"], r["model"], r["family"]; row = res[(res["target"] == t) & (res["model"] == m)].iloc[0]
        metrics = {"rmse": row["rmse"], "mae": row["mae"], "r2": row["r2"], "rmse_gain_vs_naive": row["rmse_gain_vs_naive_%"]}
        with tempfile.TemporaryDirectory() as d:
            save_artifact(d, {"target": t, "model": m, "family": fam, "base_column": tm.TARGETS[t], "features": feats}, fam, arts[(t, m)])
            register(mr, f"aw_{t}", metrics, "rmse", "min", f"{m} ({fam}) 24h-ahead forecast for {t}", d)

    clf, rfeats, amt, rres = rm.run()
    row = rres[(rres["target"] == "rain_probability") & (rres["model"] == "random_forest")].iloc[0]
    with tempfile.TemporaryDirectory() as d:
        save_artifact(d, {"target": "rain_probability", "model": "random_forest", "family": "rain", "features": rfeats, "mean_rain_mm": amt},
                      "rain", {"model": clf, "features": rfeats, "mean_rain_mm": amt})
        register(mr, "aw_rain_probability", {k: row[k] for k in ["brier", "auc", "pr_auc", "rmse", "mae", "r2"]}, "brier", "min",
                 "RandomForest probability of >0.1 mm rain 24h ahead", d)

if __name__ == "__main__":
    run()