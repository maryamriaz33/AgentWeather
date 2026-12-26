from report_agent import run_report
from call_log import log_report

def make_report_node(fs, hist=None):
    def report_node(state):
        try:
            report, rows = run_report(state["forecast"], state.get("alerts", []), hist)
        except Exception as e:
            print("WARNING report agent:", e)
            return {"report": {}, "calls": state.get("calls", [])}
        try:
            log_report(fs, state["issued_at"], state["target_time"], report)
        except Exception as e:
            print("WARNING report logging:", e)
        return {"report": report, "calls": state.get("calls", []) + rows}
    return report_node