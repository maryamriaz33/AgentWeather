import numpy as np
import pandas as pd

NUM_COLS = ["temp_owm", "humidity_owm", "pressure", "wind_speed", "wind_deg", "precip_mm",
            "clouds", "aqi", "pm25", "pm10", "no2", "o3", "uv_index", "rain_prob"]

def fuse(df):
    """One record per hour: sort, drop duplicate timestamps (keep latest), reindex to a full hourly grid."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")
    return df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h", name="timestamp"))

def impute(df):
    """Strategy: flag -> interpolate gaps <=3h -> same hour previous day -> ffill/bfill. Precipitation gaps become 0."""
    df = df.copy()
    for c in NUM_COLS:
        if c not in df: df[c] = np.nan
        df[f"{c}_imputed"] = df[c].isna().astype(int)
        df[c] = df[c].interpolate(method="time", limit=3, limit_area="inside")
        df[c] = df[c].fillna(df[c].shift(24))
        df[c] = df[c].ffill().bfill()
    df["precip_mm"] = df["precip_mm"].fillna(0)
    return df