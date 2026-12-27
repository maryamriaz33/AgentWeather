from alert_agent import run_alerts, template_alerts
from call_log import log_alerts

def make_alert_node(fs):
    def alert_node(state):
        calls = state.get("calls", [])
        try:
            alerts, rows = run_alerts(state["forecast"], state.get("path"))
        except Exception as e:           # never lose an alert: fall back to rules + template advice
            print("WARNING alert agent:", e)
            try:
                alerts, rows = template_alerts(state["forecast"], state.get("path")), []
            except Exception as e2:
                print("WARNING alert fallback:", e2)
                return {"alerts": [], "calls": calls}
        try:
            log_alerts(fs, state["issued_at"], state["target_time"], alerts)
        except Exception as e:
            print("WARNING alert logging:", e)
        return {"alerts": alerts, "calls": calls + rows}
    return alert_node