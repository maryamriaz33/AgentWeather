import os
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from config import LAT, LON

VARS = {"temperature_2m": "temp_owm", "relative_humidity_2m": "humidity_owm", "pressure_msl": "pressure",
        "wind_speed_10m": "wind_speed", "cloud_cover": "clouds", "precipitation": "precip_mm"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model_results")

def fetch_long(years=3):
    end = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=7); cur = end - pd.DateOffset(years=years); parts = []
    while cur < end:
        nxt = min(cur + pd.Timedelta(days=364), end)
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params={
            "latitude": LAT, "longitude": LON, "start_date": cur.date().isoformat(), "end_date": nxt.date().isoformat(),
            "hourly": ",".join(VARS), "wind_speed_unit": "ms", "timezone": "UTC"})
        r.raise_for_status(); parts.append(pd.DataFrame(r.json()["hourly"])); cur = nxt + pd.Timedelta(days=1)
    df = pd.concat(parts).rename(columns={"time": "timestamp", **VARS})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.drop_duplicates("timestamp").set_index("timestamp").sort_index().astype(float).asfreq("h").interpolate(limit=6).ffill().bfill()

def rain_features(df):
    f = df.copy(); h = f.index
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * h.hour / 24), np.cos(2 * np.pi * h.hour / 24)
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * h.month / 12), np.cos(2 * np.pi * h.month / 12)
    for c in ["pressure", "humidity_owm", "temp_owm", "clouds"]: f[f"{c}_d3"], f[f"{c}_d24"] = f[c].diff(3), f[c].diff(24)
    f["humidity_roll24"], f["wind_roll24"] = f["humidity_owm"].rolling(24).mean(), f["wind_speed"].rolling(24).mean()
    f["precip_sum6"], f["precip_sum24"] = f["precip_mm"].rolling(6).sum(), f["precip_mm"].rolling(24).sum()
    f["rain_now"] = (f["precip_mm"] > 0.1).astype(float)
    return f

def prob_scores(y, p):
    return {"auc": roc_auc_score(y, p) if y.nunique() > 1 else np.nan, "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)), "r2": float(r2_score(y, p))}

def run():
    f = rain_features(fetch_long()); future = f["precip_mm"].shift(-24)
    f["y_mm"], f["y_rain"] = future, (future > 0.1).astype(float).where(future.notna())
    d = f.dropna(); feats = [c for c in d.columns if not c.startswith("y_")]
    n = int(len(d) * 0.8); tr, va = d.iloc[:n - 24], d.iloc[n:]
    print(f"rows {len(d)} | train {len(tr)} ({tr.index.min().date()} -> {tr.index.max().date()}) | validation {len(va)} ({va.index.min().date()} -> {va.index.max().date()})")
    print(f"rainy target hours: train {int(tr['y_rain'].sum())} ({tr['y_rain'].mean()*100:.2f}%) | validation {int(va['y_rain'].sum())} ({va['y_rain'].mean()*100:.2f}%)")
    if va["y_rain"].sum() < 15: print("WARNING: very few rainy hours in validation, scores are unreliable")

    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=42).fit(tr[feats], tr["y_rain"])
    p = clf.predict_proba(va[feats])[:, 1]; amt = tr.loc[tr["y_rain"] == 1, "y_mm"].mean(); base = float(tr["y_rain"].mean())
    y = va["y_rain"]; n_events = int(y.sum())
    s_naive, s_clim, s_rf = prob_scores(y, va["rain_now"]), prob_scores(y, np.full(len(va), base)), prob_scores(y, p)
    best_base = min(s_naive["brier"], s_clim["brier"])           # the forecast must beat the better of: "same as 24 h ago" and "always the long-run rain frequency"
    skill = float(100 * (1 - s_rf["brier"] / best_base)) if best_base > 0 else np.nan
    extra = {"n_val": len(va), "n_events": n_events, "base_rate": round(base, 4), "reliable": n_events >= 30}
    rows = [{"target": "rain_probability", "model": "naive_24h", **s_naive, "brier_skill_%": 0.0, **extra},
            {"target": "rain_probability", "model": "climatology", **s_clim, "brier_skill_%": float(100 * (1 - s_clim["brier"] / s_naive["brier"])) if s_naive["brier"] > 0 else np.nan, **extra},
            {"target": "rain_probability", "model": "random_forest", **s_rf, "brier_skill_%": skill, **extra}]
    mm = lambda y_, q: {"rmse": float(np.sqrt(mean_squared_error(y_, q))), "mae": float(mean_absolute_error(y_, q)), "r2": float(r2_score(y_, q))}
    rows += [{"target": "precip_mm", "model": "naive_24h", **mm(va["y_mm"], va["precip_mm"])},
             {"target": "precip_mm", "model": "rf_prob_x_mean_amount", **mm(va["y_mm"], p * amt)}]
    res = pd.DataFrame(rows).round(4); os.makedirs(OUT, exist_ok=True); res.to_csv(f"{OUT}/rain_results.csv", index=False); print(res.to_string(index=False))
    print(f"Brier skill against the better baseline: {skill:.1f}% ({n_events} rainy hours in validation" + ("" if n_events >= 30 else ", too few to be reliable") + ")")
    ts = lambda t: float(pd.Timestamp(t).timestamp())
    info = {"val_rows": len(va), "val_start_ts": ts(va.index.min()), "val_end_ts": ts(va.index.max()), "train_end_ts": ts(tr.index.max()),
            "n_events": n_events, "base_rate": base, "brier_skill": skill if np.isfinite(skill) else 0.0, "brier_naive": s_naive["brier"], "brier_clim": s_clim["brier"]}
    return clf, feats, float(amt), res, info

if __name__ == "__main__":
    run()