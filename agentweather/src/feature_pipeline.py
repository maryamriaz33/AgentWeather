import pandas as pd
from hops import get_fs
from ingest import fetch_all
from fuse_impute import fuse, impute, NUM_COLS
from features import add_features
from targets import sync_targets
from safe_write import safe_insert

VERSION = 3

def get_groups(fs):
    kw = dict(version=VERSION, primary_key=["timestamp"], event_time="timestamp", time_travel_format="HUDI", statistics_config={"enabled": False})
    raw_fg = fs.get_or_create_feature_group(name="raw_observations", description="Raw hourly observations", **kw)
    feat_fg = fs.get_or_create_feature_group(name="weather_features", description="Imputed and engineered hourly features", **kw)
    tgt_fg = fs.get_or_create_feature_group(name="weather_targets", description="24h-ahead targets, written once the future observation exists", **kw)
    return raw_fg, feat_fg, tgt_fg

def run():
    fs = get_fs()
    raw_fg, feat_fg, tgt_fg = get_groups(fs)

    new = fetch_all().reindex(columns=["timestamp"] + NUM_COLS)
    new[NUM_COLS] = new[NUM_COLS].astype(float)
    new["timestamp"] = pd.to_datetime(new["timestamp"], utc=True)
    ts = new["timestamp"].iloc[0]

    try:
        hist = raw_fg.read() if raw_fg.id else pd.DataFrame()
    except Exception as e:
        print("No history yet:", e)
        hist = pd.DataFrame()

    if len(hist) and (pd.to_datetime(hist["timestamp"], utc=True) == ts).any():
        print("Hour already stored, skipping insert:", ts)
        return

    raw_all = pd.concat([d for d in (hist, new) if len(d)], ignore_index=True)
    full = add_features(impute(fuse(raw_all)))
    latest = full.tail(1).reset_index()

    for d in (new, latest):
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).astype("datetime64[us, UTC]")

    safe_insert(raw_fg, new)
    safe_insert(feat_fg, latest)
    try:
        sync_targets(full, tgt_fg)
    except Exception as e:
        print(f"WARNING: targets not synced, the next run retries them: {type(e).__name__}: {str(e)[:120]}")
    print("Inserted raw + feature row for", ts)

if __name__ == "__main__":
    run()