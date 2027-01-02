import pandas as pd
from hops import get_fs

def _fg(fs, name, desc, pk):
    return fs.get_or_create_feature_group(name=name, version=1, primary_key=[pk], event_time="timestamp",
                                          description=desc, online_enabled=False, time_travel_format="HUDI",
                                          statistics_config={"enabled": False})

def _clean(rows):
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[us, UTC]")
    if "threshold" in df:
        df["threshold"] = df["threshold"].astype(float)
    return df

def log_calls(fs, rows):
    """Agent call log. Failures = rows where status == 'failed' (the failure log is a filtered view)."""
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

def report_state(fs, previous_issued_at):
    """(time of the newest report or None, {(metric, level)} of the previous run's alerts)."""
    last = None
    try:
        r = fs.get_feature_group("weather_report_log", version=1).read()
        if len(r): last = pd.to_datetime(r["timestamp"], utc=True).max()
    except Exception:
        pass
    keys = set()
    if previous_issued_at:
        try:
            a = fs.get_feature_group("alert_log", version=1).read()
            a["timestamp"] = pd.to_datetime(a["timestamp"], utc=True)
            a = a[a["timestamp"] == pd.to_datetime(previous_issued_at, utc=True)]
            keys = set(zip(a["metric"], a["level"]))
        except Exception:
            pass
    return last, keys

def drift_state(fs, n=2):
    """(time of the last retraining trigger or None, the last n drift checks as dicts, newest first)."""
    try:
        df = fs.get_feature_group("drift_log", version=1).read()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True); df = df.sort_values("timestamp")
        trig = df[df["triggered"] == True]
        last = trig["timestamp"].max() if len(trig) else None
        hist = df.tail(n).iloc[::-1][["data_drift", "model_drift"]].to_dict("records")
        return last, hist
    except Exception:
        return None, []
