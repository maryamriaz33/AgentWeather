import pandas as pd
from hops import get_fs
from feature_pipeline import get_groups

fs = get_fs(); groups = dict(zip(["raw", "features", "targets"], get_groups(fs)))
for n, fg in groups.items():
    d = pd.to_datetime(fg.read()["timestamp"], utc=True).sort_values()
    miss = pd.date_range(d.min(), d.max(), freq="h").difference(d)
    print(f"{n:9s} rows {len(d)} | {d.min()} -> {d.max()} | missing hours: {len(miss)} {[str(m) for m in miss[:10]]}")