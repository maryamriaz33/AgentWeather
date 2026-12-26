import pandas as pd

def _fg(fs, name, desc, pk):
    return fs.get_or_create_feature_group(name=name, version=1, primary_key=[pk], event_time="timestamp",
                                          description=desc, online_enabled=False, time_travel_format="HUDI")

def _clean(rows):
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[us, UTC]")
    if "threshold" in df:
        df["threshold"] = df["threshold"].astype(float)
    return df

def log_calls(fs, rows):
    """Failure log = rows where status == 'failed'."""
    if rows:
        _fg(fs, "agent_call_log", "LLM agent calls: prompt, response, latency, status", "call_id") \
            .insert(_clean(rows), write_options={"wait_for_job": False})

def log_alerts(fs, issued_at, target_time, alerts):
    if not alerts:
        return
    rows = [{"alert_id": f"{pd.Timestamp(issued_at).strftime('%Y%m%dT%H%M%S')}_{a['metric']}",
             "timestamp": issued_at, "target_time": str(target_time), **a} for a in alerts]
    _fg(fs, "alert_log", "Alerts issued by the Alert Agent", "alert_id") \
        .insert(_clean(rows), write_options={"wait_for_job": False})

def log_report(fs, issued_at, target_time, report):
    if not report:
        return
    row = {"report_id": pd.Timestamp(issued_at).strftime("%Y%m%dT%H%M%S"), "timestamp": issued_at,
           "target_time": str(target_time), **report}
    _fg(fs, "weather_report_log", "News-style reports from the Weather Report Agent", "report_id") \
        .insert(_clean([row]), write_options={"wait_for_job": False})

def log_drift(fs, issued_at, row):
    r = {"drift_id": pd.Timestamp(issued_at).strftime("%Y%m%dT%H%M%S"), "timestamp": issued_at, **row}
    _fg(fs, "drift_log", "Drift Agent checks: data drift, model drift, retraining trigger", "drift_id") \
        .insert(_clean([r]), write_options={"wait_for_job": False})

def last_trigger_time(fs):
    """Time of the most recent retraining trigger, or None."""
    try:
        df = fs.get_feature_group("drift_log", version=1).read()
        df = df[df["triggered"] == True]
        return pd.to_datetime(df["timestamp"], utc=True).max() if len(df) else None
    except Exception:
        return None