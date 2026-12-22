import pandas as pd
from safe_write import safe_insert

TARGET_MAP = {"target_aqi": "aqi", "target_temp": "temp_owm", "target_humidity": "humidity_owm",
              "target_wind_speed": "wind_speed", "target_wind_u": "wind_u", "target_wind_v": "wind_v",
              "target_uv": "uv_index", "target_precip_mm": "precip_mm"}

def build_targets(full):
    """Target for hour T = observation at T+24h. The last 24 rows have no target and are dropped."""
    t = pd.DataFrame({k: full[v].shift(-24) for k, v in TARGET_MAP.items()}, index=full.index)
    future_rain = full["precip_mm"].shift(-24)
    t["target_rain"] = (future_rain > 0.1).astype(float).where(future_rain.notna())
    return t.dropna()

def sync_targets(full, tgt_fg, wait=True):
    """Insert only targets that are not stored yet (append-only)."""
    t = build_targets(full)
    try:
        have = tgt_fg.read() if tgt_fg.id else pd.DataFrame()
    except Exception:
        have = pd.DataFrame()
    if len(have):
        t = t[~t.index.isin(pd.DatetimeIndex(pd.to_datetime(have["timestamp"], utc=True)))]
    if t.empty:
        print("No new targets"); return 0
    t = t.reset_index()
    t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True).astype("datetime64[us, UTC]")
    safe_insert(tgt_fg, t, wait=wait)
    print("Inserted targets:", len(t)); return len(t)