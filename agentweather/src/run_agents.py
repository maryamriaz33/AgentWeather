import json
import pandas as pd
from hops import get_project
from feature_pipeline import get_groups
from ledger import get_ledger_fg, load_previous
from graph import build_graph

def main():
    project = get_project(); fs = project.get_feature_store(); mr = project.get_model_registry()
    _, feat_fg, _ = get_groups(fs)
    full = feat_fg.read(); full["timestamp"] = pd.to_datetime(full["timestamp"], utc=True)
    full = full.sort_values("timestamp").set_index("timestamp")
    hist = full.tail(720)
    age = pd.Timestamp.now(tz="UTC") - hist.index[-1]
    if age > pd.Timedelta(hours=3): print(f"WARNING: newest features are {age} old")
    ledger_fg = get_ledger_fg(fs)
    out = build_graph(mr, hist, ledger_fg, fs=fs, full=full).invoke({"previous": load_previous(ledger_fg, hist.index[-1])})
    calls = out.get("calls", [])
    summary = {"issued_at": out["issued_at"], "target_time": out["target_time"], "forecast": out["forecast"], "sources": out["sources"],
               "hours_forecast": len(out.get("path", [])),
               "alerts": [{k: a[k] for k in ("metric", "level", "value", "target_time", "source") if k in a} for a in out.get("alerts", [])],
               "report": out.get("report") or "not due (daily at 6 am or on a new alert)", "drift": out.get("drift", {}),
               "llm_calls": [{"agent": c["agent"], "model": c["model"], "status": c["status"], "ms": c["latency_ms"]} for c in calls]}
    print(json.dumps(summary, indent=2, default=str))
    return out

if __name__ == "__main__":
    main()
