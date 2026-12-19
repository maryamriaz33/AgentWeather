import numpy as np
import pandas as pd
from fuse_impute import fuse, impute, NUM_COLS
from features import add_features

n = 120
ts = pd.date_range("2026-12-01", periods=n, freq="h", tz="UTC")
rng = np.random.default_rng(0)
raw = pd.DataFrame({c: rng.normal(50, 5, n) for c in NUM_COLS}); raw["timestamp"] = ts
raw["wind_deg"] = rng.uniform(0, 360, n); raw["precip_mm"] = 0.0
raw = raw.drop(index=[10, 11, 30, 31, 32, 33, 34, 35]).reset_index(drop=True)  # simulate API downtime
raw.loc[50, "aqi"] = np.nan

df = add_features(impute(fuse(raw)))
print("rows:", len(df), "| remaining NaN in raw cols:", df[NUM_COLS].isna().sum().sum())
print("imputed flags:", {c: int(df[f"{c}_imputed"].sum()) for c in ["aqi", "temp_owm"]})
print(df[["aqi", "aqi_diff1", "aqi_roll24_mean", "aqi_lag24", "hour_sin", "wind_u"]].tail(3))