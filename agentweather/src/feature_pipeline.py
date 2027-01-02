import pandas as pd
from hops import get_fs
from ingest import fetch_all
from fuse_impute import fuse, impute, NUM_COLS
from features import add_features
from targets import sync_targets
from safe_write import safe_insert, soft_insert

VERSION = 3          # weather_features and weather_targets
RAW_FIRST = 4        # raw_observations versions are tried in order: 4, 5, 6 ... (see get_groups)
MIN_RAW_ROWS = 48    # fewer raw rows than this means the group is new or was reset: backfill first

def _has_job(fg):
    try:
        fg.materialization_job
        return True
    except Exception:
        return False

def get_groups(fs):
    kw = dict(primary_key=["timestamp"], event_time="timestamp", time_travel_format="HUDI", statistics_config={"enabled": False})
    raw_fg = None
    for v in range(RAW_FIRST, RAW_FIRST + 8):       # newest raw version that has a working materialization job
        fg = fs.get_or_create_feature_group(name="raw_observations", description="Raw hourly observations", version=v, **kw)
        if _has_job(fg):
            raw_fg = fg
            break
        print(f"[raw] version {v} has no materialization job, trying the next one")
    if raw_fg is None:
        raise RuntimeError("no usable raw_observations version")
    feat_fg = fs.get_or_create_feature_group(name="weather_features", description="Imputed and engineered hourly features", version=VERSION, **kw)
    tgt_fg = fs.get_or_create_feature_group(name="weather_targets", description="24h-ahead targets, written once the future observation exists", version=VERSION, **kw)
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

    if len(hist) < MIN_RAW_ROWS:                     # new or reset raw group: rebuild history first, so features are not built from one row
        print(f"Raw history has only {len(hist)} rows, running the backfill first")
        import backfill                              # imported here because backfill imports this file
        backfill.run()
        return

    if (pd.to_datetime(hist["timestamp"], utc=True) == ts).any():
        print("Hour already stored, skipping insert:", ts)
        return

    raw_all = pd.concat([d for d in (hist, new) if len(d)], ignore_index=True)
    full = add_features(impute(fuse(raw_all)))
    latest = full.tail(1).reset_index()

    for d in (new, latest):
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).astype("datetime64[us, UTC]")

    soft_insert(raw_fg, new)                         # a raw-group problem must not stop features, forecasts and alerts
    safe_insert(feat_fg, latest)
    try:
        sync_targets(full, tgt_fg)
    except Exception as e:
        print(f"WARNING: targets not synced, the next run retries them: {type(e).__name__}: {str(e)[:120]}")
    print("Inserted raw + feature row for", ts)

if __name__ == "__main__":
    run()
