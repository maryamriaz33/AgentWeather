from drift_agent import run_drift
from call_log import log_drift, last_trigger_time

def make_drift_node(fs, full, ledger_fg, mr):
    def drift_node(state):
        try:
            ledger = None
            try:
                ledger = ledger_fg.read()
            except Exception as e:
                print("WARNING drift: cannot read ledger:", e)
            row = run_drift(full, ledger, mr, state["issued_at"], last_trigger_time(fs))
        except Exception as e:
            print("WARNING drift agent:", e)
            return {"drift": {}}
        try:
            log_drift(fs, state["issued_at"], row)
        except Exception as e:
            print("WARNING drift logging:", e)
        return {"drift": row}
    return drift_node