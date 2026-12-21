from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from forecast_agent import run_forecast
from ledger import append_forecasts

class State(TypedDict, total=False):
    issued_at: str
    target_time: str
    forecast: dict
    sources: dict
    previous: dict
    alerts: list
    report: str
    drift: dict

def build_graph(mr, hist, ledger_fg):
    def forecast_node(state):
        r = run_forecast(mr, hist)
        append_forecasts(ledger_fg, r["issued_at"], r["target_time"], r["forecast"], r["sources"])
        return {"issued_at": str(r["issued_at"]), "target_time": str(r["target_time"]), "forecast": r["forecast"], "sources": r["sources"]}
    g = StateGraph(State)
    g.add_node("forecast", forecast_node)
    g.add_edge(START, "forecast")
    g.add_edge("forecast", END)
    return g.compile()