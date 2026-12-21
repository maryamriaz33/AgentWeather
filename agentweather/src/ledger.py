import pandas as pd

def get_ledger_fg(fs):
    return fs.get_or_create_feature_group(name="forecast_ledger", version=1, primary_key=["forecast_id"], event_time="issued_at", time_travel_format="HUDI",
                                          description="Every forecast made by the agents: issue time, target time, metric, forecast, source model")

def append_forecasts(fg, issued_at, target_time, forecast, sources, wait=False):
    """Append-only: every run gets a unique forecast_id, so existing rows are never updated."""
    run = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S")
    df = pd.DataFrame([{"forecast_id": f"{run}|{m}", "issued_at": issued_at, "target_time": target_time, "metric": m, "forecast": float(v),
                        "source": sources.get(m, "")} for m, v in forecast.items()])
    for c in ("issued_at", "target_time"): df[c] = pd.to_datetime(df[c], utc=True).astype("datetime64[us, UTC]")
    fg.insert(df, write_options={"wait_for_job": wait})

def load_previous(fg, before):
    """Shared state between runs: the most recent forecast issued before this run."""
    try: d = fg.read() if fg.id else pd.DataFrame()
    except Exception: return {}
    if d.empty: return {}
    d["issued_at"] = pd.to_datetime(d["issued_at"], utc=True); d = d[d["issued_at"] < before]
    if d.empty: return {}
    last = d[d["issued_at"] == d["issued_at"].max()].sort_values("forecast_id").drop_duplicates("metric", keep="last")
    return {"issued_at": str(last["issued_at"].iloc[0]), "forecast": dict(zip(last["metric"], last["forecast"]))}