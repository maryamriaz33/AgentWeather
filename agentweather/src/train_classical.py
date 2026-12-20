import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from hops import get_fs
from feature_pipeline import get_groups

TARGETS = {"target_aqi": "aqi", "target_temp": "temp_owm", "target_humidity": "humidity_owm", "target_uv": "uv_index",
           "target_wind_speed": "wind_speed", "target_wind_u": "wind_u", "target_wind_v": "wind_v", "target_precip_mm": "precip_mm"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model_results")

def make_models():
    return {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "random_forest": RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=42)}

def load_dataset():
    fs = get_fs(); _, feat_fg, tgt_fg = get_groups(fs)
    ld = lambda fg: fg.read().assign(timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True)).sort_values("timestamp").set_index("timestamp")
    df = ld(feat_fg).join(ld(tgt_fg), how="inner").dropna()
    return df, [c for c in df.columns if not c.startswith("target_")]

def time_split(df, frac=0.8, embargo=24):
    n = int(len(df) * frac)
    return df.iloc[:n - embargo], df.iloc[n:]

def scores(y, p):
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)), "r2": float(r2_score(y, p))}