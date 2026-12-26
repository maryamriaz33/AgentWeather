from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from forecast_agent import run_forecast
from ledger import append_forecasts
from alert_node import make_alert_node
from report_node import make_report_node
from drift_node import make_drift_node
from call_log import log_calls

class State(TypedDict, total=False):
    issued_at: str
    target_time: str
    forecast: dict
    sources: dict
    previous: dict
    alerts: list
    calls: list
    report: dict
    drift: dict

def build_graph(mr, hist, ledger_fg, fs=None, full=None):
    def forecast_node(state):
        r = run_forecast(mr, hist)
        append_forecasts(ledger_fg, r["issued_at"], r["target_time"], r["forecast"], r["sources"])
        return {"issued_at": str(r["issued_at"]), "target_time": str(r["target_time"]), "forecast": r["forecast"], "sources": r["sources"]}

    def log_node(state):
        try:
            log_calls(fs, state.get("calls", []))
        except Exception as e:
            print("WARNING call logging:", e)
        return {}

    g = StateGraph(State)
    g.add_node("forecast", forecast_node)
    g.add_node("alert", make_alert_node(fs))
    g.add_node("report", make_report_node(fs, hist))
    g.add_node("drift", make_drift_node(fs, full if full is not None else hist, ledger_fg, mr))
    g.add_node("log", log_node)
    g.add_edge(START, "forecast")
    g.add_edge("forecast", "alert")
    g.add_edge("alert", "report")
    g.add_edge("report", "drift")
    g.add_edge("drift", "log")
    g.add_edge("log", END)
    return g.compile()