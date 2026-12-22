from alert_agent import run_alerts
from call_log import log_calls, log_alerts

def make_alert_node(fs):
    def alert_node(state):
        try:
            alerts, rows = run_alerts(state["forecast"])
        except Exception as e:
            print("WARNING alert agent:", e)
            return {"alerts": [], "calls": []}
        try:
            log_calls(fs, rows)
            log_alerts(fs, state["issued_at"], state["target_time"], alerts)
        except Exception as e:
            print("WARNING alert logging:", e)
        return {"alerts": alerts, "calls": rows}
    return alert_node