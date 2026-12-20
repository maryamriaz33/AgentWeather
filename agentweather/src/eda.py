import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf, adfuller
from hops import get_fs
from feature_pipeline import get_groups

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eda_outputs")
os.makedirs(OUT, exist_ok=True)
METRICS = {"AQI": "aqi", "Temperature (C)": "temp_owm", "Humidity (%)": "humidity_owm",
           "UV Index": "uv_index", "Wind speed (m/s)": "wind_speed", "Precipitation (mm)": "precip_mm"}

def load(fg):
    d = fg.read(); d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    return d.sort_values("timestamp").set_index("timestamp")

fs = get_fs(); raw_fg, feat_fg, tgt_fg = get_groups(fs)
raw, feat, tgt = load(raw_fg), load(feat_fg), load(tgt_fg)
print("rows raw/features/targets:", len(raw), len(feat), len(tgt), "|", feat.index.min(), "->", feat.index.max())

# 1. Summary: missingness, imputation, distribution, stationarity
rows = []
for name, c in METRICS.items():
    s = raw[c]
    rows.append({"metric": name, "n": len(s), "raw_missing_%": round(s.isna().mean() * 100, 2),
                 "imputed_hours": int(feat[f"{c}_imputed"].sum()), "mean": s.mean(), "std": s.std(), "min": s.min(),
                 "median": s.median(), "max": s.max(), "skew": s.skew(), "adf_pvalue": adfuller(feat[c].dropna())[1]})
summary = pd.DataFrame(rows).round(3); summary.to_csv(f"{OUT}/eda_summary.csv", index=False); print(summary.to_string(index=False))

# 2. Four-panel chart per metric: series, distribution, hourly profile, autocorrelation
for name, c in METRICS.items():
    s = feat[c]; fig, ax = plt.subplots(2, 2, figsize=(14, 8)); fig.suptitle(name)
    s.plot(ax=ax[0, 0], lw=0.6, label="hourly"); s.rolling(24).mean().plot(ax=ax[0, 0], lw=1.6, label="24h mean"); ax[0, 0].legend(); ax[0, 0].set_title("Time series")
    s.hist(bins=40, ax=ax[0, 1]); ax[0, 1].set_title("Distribution")
    s.groupby(s.index.hour).mean().plot(ax=ax[1, 0], marker="o"); ax[1, 0].set_title("Mean by hour of day (UTC)")
    ax[1, 1].stem(acf(s.dropna(), nlags=72)); ax[1, 1].axvline(24, ls="--", c="r"); ax[1, 1].set_title("Autocorrelation (red line = 24h)")
    fig.tight_layout(); fig.savefig(f"{OUT}/eda_{c}.png", dpi=120); plt.close(fig)

# 3. Correlation heatmap
cols = list(METRICS.values()) + ["pressure", "clouds", "pm25", "pm10", "no2", "o3"]
cm = feat[cols].corr(); fig, ax = plt.subplots(figsize=(9, 7)); im = ax.imshow(cm, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right"); ax.set_yticks(range(len(cols)), cols)
for i in range(len(cols)):
    for j in range(len(cols)): ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im); ax.set_title("Correlation"); fig.tight_layout(); fig.savefig(f"{OUT}/eda_correlation.png", dpi=120); plt.close(fig)

# 4. Wind rose
bins = np.arange(0, 361, 22.5); h, _ = np.histogram(feat["wind_deg"], bins=bins)
fig = plt.figure(figsize=(6, 6)); ax = fig.add_subplot(111, projection="polar"); ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
ax.bar(np.deg2rad(bins[:-1] + 11.25), h, width=np.deg2rad(22.5)); ax.set_title("Wind direction (hours per sector)")
fig.savefig(f"{OUT}/eda_wind_rose.png", dpi=120); plt.close(fig)

# 5. Rain frequency (class balance for the rain classifier)
rain = (feat["precip_mm"] > 0.1); print(f"Rain hours: {rain.mean() * 100:.1f}% of {len(rain)} | zero-precip hours: {(feat['precip_mm'] == 0).mean() * 100:.1f}%")
fig, ax = plt.subplots(figsize=(7, 4)); rain.groupby(rain.index.month).mean().mul(100).plot.bar(ax=ax); ax.set_ylabel("% rainy hours"); ax.set_title("Rain frequency by month")
fig.tight_layout(); fig.savefig(f"{OUT}/eda_rain_balance.png", dpi=120); plt.close(fig)

# 6. Hazard-threshold frequency (informs the Alert Agent rules)
haz = {"AQI > 100": feat["aqi"] > 100, "AQI > 150": feat["aqi"] > 150, "UV >= 6": feat["uv_index"] >= 6, "UV >= 8": feat["uv_index"] >= 8,
       "Wind >= 10.8 m/s": feat["wind_speed"] >= 10.8, "Temp >= 40 C": feat["temp_owm"] >= 40, "Humidity >= 90 %": feat["humidity_owm"] >= 90,
       "Rain > 0.1 mm": rain}
hz = pd.DataFrame({"rule": list(haz), "share_of_hours_%": [round(v.mean() * 100, 2) for v in haz.values()]}); hz.to_csv(f"{OUT}/eda_hazard_rates.csv", index=False); print(hz.to_string(index=False))

# 7. Naive baseline preview: value now predicts value 24h ahead
d = feat.join(tgt, how="inner"); pairs = {"aqi": "target_aqi", "temp_owm": "target_temp", "humidity_owm": "target_humidity",
                                         "uv_index": "target_uv", "wind_speed": "target_wind_speed", "precip_mm": "target_precip_mm"}
base = pd.DataFrame([{"metric": c, "naive_rmse": np.sqrt(((d[c] - d[t]) ** 2).mean()), "naive_mae": (d[c] - d[t]).abs().mean(),
                      "naive_r2": 1 - ((d[c] - d[t]) ** 2).sum() / ((d[t] - d[t].mean()) ** 2).sum(), "corr": d[c].corr(d[t])} for c, t in pairs.items()]).round(3)
base.to_csv(f"{OUT}/eda_naive_baseline.csv", index=False); print(base.to_string(index=False))
print("Saved to", os.path.abspath(OUT))