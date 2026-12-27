"""Explainability (SHAP + LIME) for the forecast models. Run locally after training:  python explain.py
Writes small CSV/JSON files to agentweather/dashboard/explain/ which the dashboard reads (commit them)."""
import json
import os
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
import train_classical as tc
import rain_model as rm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dashboard", "explain")
LABEL = {"aqi": "Air quality (AQI)", "temperature": "Temperature", "humidity": "Humidity", "uv": "UV index",
         "wind": "Wind speed", "rain": "Chance of rain"}
TARGET = {"aqi": "target_aqi", "temperature": "target_temp", "humidity": "target_humidity", "uv": "target_uv", "wind": "target_wind_speed"}
N_SHAP, N_POINTS, TOP = 300, 250, 12

def _shap_values(model, Xs):
    """SHAP values for a fitted sklearn Pipeline(StandardScaler, Ridge) or a tree model."""
    if hasattr(model, "named_steps"):
        sc, est = model.named_steps["standardscaler"], model.steps[-1][1]
        Z = sc.transform(Xs)
        sv = shap.LinearExplainer(est, Z).shap_values(Z)
    else:
        sv = shap.TreeExplainer(model).shap_values(Xs)
    if isinstance(sv, list): sv = sv[-1]
    sv = np.asarray(sv)
    return sv[:, :, -1] if sv.ndim == 3 else sv

def _save(key, model_name, model, tr_X, va_X, predict, mode, label_idx=None):
    os.makedirs(OUT, exist_ok=True)
    Xs = va_X.sample(min(N_SHAP, len(va_X)), random_state=0).sort_index()
    sv = _shap_values(model, Xs)
    imp = pd.DataFrame({"feature": Xs.columns, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
    imp.head(25).to_csv(f"{OUT}/shap_{key}.csv", index=False)
    top = imp["feature"].head(TOP).tolist(); pts = []
    for f in top:
        j = list(Xs.columns).index(f); v = Xs[f].rank(pct=True).to_numpy()
        for i in range(min(N_POINTS, len(Xs))):
            pts.append((f, float(sv[i, j]), float(v[i])))
    pd.DataFrame(pts, columns=["feature", "shap", "value_pct"]).to_csv(f"{OUT}/shap_points_{key}.csv", index=False)
    lime = LimeTabularExplainer(tr_X.to_numpy(float), feature_names=list(tr_X.columns), mode=mode, random_state=0, discretize_continuous=True)
    row = va_X.iloc[-1]
    ex = lime.explain_instance(row.to_numpy(float), predict, num_features=10, **({"labels": (label_idx,)} if label_idx is not None else {}))
    items = ex.as_list(label=label_idx) if label_idx is not None else ex.as_list()
    pred = float(predict(row.to_numpy(float)[None, :])[0] if label_idx is None else predict(row.to_numpy(float)[None, :])[0, label_idx])
    json.dump({"time": str(va_X.index[-1]), "prediction": round(pred, 4), "items": [[r, round(float(w), 4)] for r, w in items]},
              open(f"{OUT}/lime_{key}.json", "w"), indent=1)
    return {"label": LABEL[key], "model": model_name, "rows_explained": int(len(Xs))}

def main():
    df, feats = tc.load_dataset(); tr, va = tc.time_split(df); index = {}
    for key, tgt in TARGET.items():
        best = None
        for name, m in tc.make_models().items():
            m.fit(tr[feats], tr[tgt]); rmse = tc.scores(va[tgt], m.predict(va[feats]))["rmse"]
            if best is None or rmse < best[0]: best = (rmse, name, m)
        _, name, model = best
        pred = lambda X, m=model, c=feats: m.predict(pd.DataFrame(X, columns=c))
        index[key] = _save(key, {"ridge": "Ridge regression", "random_forest": "Random forest"}[name], model, tr[feats], va[feats], pred, "regression")
        print("explained", key, name)
    f = rm.rain_features(rm.fetch_long()); fut = f["precip_mm"].shift(-24)
    f["y_mm"], f["y_rain"] = fut, (fut > 0.1).astype(float).where(fut.notna())
    d = f.dropna(); rf = [c for c in d.columns if not c.startswith("y_")]; n = int(len(d) * 0.8); rtr, rva = d.iloc[:n - 24], d.iloc[n:]
    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=42).fit(rtr[rf], rtr["y_rain"])
    pred = lambda X: clf.predict_proba(pd.DataFrame(X, columns=rf))
    index["rain"] = _save("rain", "Random forest (rain classifier)", clf, rtr[rf], rva[rf], pred, "classification", label_idx=1)
    index["_created"] = str(pd.Timestamp.now(tz="UTC"))
    json.dump(index, open(f"{OUT}/index.json", "w"), indent=1)
    print("written to", os.path.abspath(OUT))

if __name__ == "__main__":
    main()