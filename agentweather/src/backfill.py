import pandas as pd
import requests
from config import LAT, LON
from hops import get_fs
from fuse_impute import fuse, impute, NUM_COLS
from features import add_features
from targets import sync_targets
from feature_pipeline import get_groups
from safe_write import safe_insert, soft_insert

DAYS = 90
W_MAP = {"temperature_2m": "temp_owm", "relative_humidity_2m": "humidity_owm", "pressure_msl": "pressure",
         "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_deg", "precipitation": "precip_mm",
         "cloud_cover": "clouds", "uv_index": "uv_index", "precipitation_probability": "rain_prob"}
A_MAP = {"us_aqi": "aqi", "pm2_5": "pm25", "pm10": "pm10", "nitrogen_dioxide": "no2", "ozone": "o3"}

def get_df(url, hourly, rename, extra=None):
    p = {"latitude": LAT, "longitude": LON, "past_days": DAYS, "forecast_days": 1, "timezone": "UTC", "hourly": ",".join(hourly)}
    r = requests.get(url, params={**p, **(extra or {})}, timeout=90); r.raise_for_status()
    return pd.DataFrame(r.json()["hourly"]).rename(columns={**rename, "time": "timestamp"})

def fetch_history():
    w = get_df("https://api.open-meteo.com/v1/forecast", list(W_MAP), W_MAP, {"wind_speed_unit": "ms"})
    a = get_df("https://air-quality-api.open-meteo.com/v1/air-quality", list(A_MAP), A_MAP)
    df = w.merge(a, on="timestamp", how="left")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[df["timestamp"] < pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=2)]
    return df.reindex(columns=["timestamp"] + NUM_COLS).astype({c: float for c in NUM_COLS})

def run():
    fs = get_fs()
    raw_fg, feat_fg, tgt_fg = get_groups(fs)
    hist = raw_fg.read() if raw_fg.id else pd.DataFrame()
    bf = fetch_history()
    print("Fetched history rows:", len(bf), "|", bf["timestamp"].min(), "->", bf["timestamp"].max())
    if len(hist):
        bf = bf[~bf["timestamp"].isin(pd.to_datetime(hist["timestamp"], utc=True))]
    print("New raw rows to insert:", len(bf))

    raw_all = pd.concat([d for d in (hist, bf) if len(d)], ignore_index=True)
    raw_all["timestamp"] = pd.to_datetime(raw_all["timestamp"], utc=True)
    full = add_features(impute(fuse(raw_all)))

    if len(bf):
        b = bf.copy(); b["timestamp"] = pd.to_datetime(b["timestamp"], utc=True).astype("datetime64[us, UTC]")
        soft_insert(raw_fg, b)          # a raw-group problem must not stop the features below

    have = pd.DatetimeIndex(pd.to_datetime(feat_fg.read()["timestamp"], utc=True)) if feat_fg.id else pd.DatetimeIndex([], tz="UTC")
    need = full[~full.index.isin(have)].reset_index()
    print("Feature rows missing and now inserted:", len(need))
    if len(need):
        need["timestamp"] = pd.to_datetime(need["timestamp"], utc=True).astype("datetime64[us, UTC]")
        safe_insert(feat_fg, need)

    sync_targets(full, tgt_fg)
    print("Empty columns after imputation:", [c for c in NUM_COLS if full[c].isna().all()])

if __name__ == "__main__":
    run()