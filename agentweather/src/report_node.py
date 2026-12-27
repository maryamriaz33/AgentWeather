import pandas as pd
from report_agent import run_report, template_report, build_facts
from call_log import log_calls, log_report, report_state

DAILY_HOUR_PKT = 6      # the daily bulletin is written by the first run at or after 6 am Karachi time

def report_reasons(issued_at, alerts, last_report, prev_alert_keys):
    """Why a report is due now: 'first', 'daily' and/or 'new alert'. Empty list = not due."""
    now = pd.Timestamp(issued_at)
    now = now.tz_convert("Asia/Karachi") if now.tzinfo else now.tz_localize("UTC").tz_convert("Asia/Karachi")
    cut = now.normalize() + pd.Timedelta(hours=DAILY_HOUR_PKT)
    out = []
    if last_report is None:
        out.append("first")
    elif now >= cut and last_report < cut.tz_convert("UTC"):
        out.append("daily")
    if {(a["metric"], a["level"]) for a in alerts} - set(prev_alert_keys):
        out.append("new alert")
    return out

def make_report_node(fs, hist=None):
    def report_node(state):
        calls, alerts, path = state.get("calls", []), state.get("alerts", []), state.get("path")
        try:
            last, prev_keys = report_state(fs, (state.get("previous") or {}).get("issued_at"))
            why = report_reasons(state["issued_at"], alerts, last, prev_keys)
        except Exception as e:
            print("WARNING report schedule:", e); why = ["schedule unavailable"]
        if not why:
            return {"report": {}, "calls": calls}
        try:
            report, rows = run_report(state["forecast"], alerts, hist, path)
        except Exception as e:                       # never lose a report: fall back to the template text
            print("WARNING report agent:", e)
            try:
                report, rows = {**template_report(build_facts(state["forecast"], alerts, hist, path), alerts), "source": "template"}, []
            except Exception as e2:
                print("WARNING report fallback:", e2)
                return {"report": {}, "calls": calls}
        report["reason"] = "+".join(why)
        try:
            log_report(fs, state["issued_at"], state["target_time"], {k: v for k, v in report.items() if k != "reason"})
        except Exception as e:
            print("WARNING report logging:", e)
        return {"report": report, "calls": calls + rows}
    return report_node

def make_log_node(fs):
    def log_node(state):
        try:
            log_calls(fs, state.get("calls", []))   # one write per run for the whole call log
        except Exception as e:
            print("WARNING call logging:", e)
        return {}
    return log_node