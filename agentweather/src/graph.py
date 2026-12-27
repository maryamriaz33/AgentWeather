from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from forecast_agent import run_forecast
from ledger import append_path
from alert_node import make_alert_node
from report_node import make_report_node, make_log_node
from drift_node import make_drift_node

class State(TypedDict, total=False):
    issued_at: str
    target_time: str
    forecast: dict
    path: list
    sources: dict
    previous: dict
    alerts: list
    calls: list
    report: dict
    drift: dict

def build_graph(mr, hist, ledger_fg, fs=None, full=None):
    def forecast_node(state):
        r = run_forecast(mr, hist)
        try:
            n = append_path(ledger_fg, r["path"], r["sources"])
            print(f"ledger: {n} new forecast rows")
        except Exception as e:
            print("WARNING ledger write:", e)
        path = [{"issued_at": str(p["issued_at"]), "target_time": str(p["target_time"]), "forecast": p["forecast"]} for p in r["path"]]
        return {"issued_at": str(r["issued_at"]), "target_time": str(r["target_time"]), "forecast": r["forecast"], "sources": r["sources"], "path": path, "calls": []}
    g = StateGraph(State)
    g.add_node("forecast", forecast_node)
    last = "forecast"
    if fs is not None:
        g.add_node("alert", make_alert_node(fs)); g.add_node("report", make_report_node(fs, hist))
        g.add_node("drift", make_drift_node(fs, full if full is not None else hist, ledger_fg, mr)); g.add_node("log", make_log_node(fs))
        g.add_edge(START, "forecast")
        for a, b in (("forecast", "alert"), ("alert", "report"), ("report", "drift"), ("drift", "log"), ("log", END)):
            g.add_edge(a, b)
    else:
        g.add_edge(START, "forecast"); g.add_edge("forecast", END)
    return g.compile()
