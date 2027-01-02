"""AgentWeather dashboard (Flask). Reads live Hopsworks data through a background refresher (store.py)."""
import json
import os
import threading
import time

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

import views as V
import transforms as T
from store import STORE

app = Flask(__name__)
STORE.start()

_cache = {"key": None, "body": None}
_lock = threading.Lock()
_check = {"at": 0.0, "result": None}


def _json(obj, status=200):
    r = Response(json.dumps(obj, allow_nan=False), status=status, mimetype="application/json")
    r.headers["Cache-Control"] = "no-store"
    return r


@app.get("/")
def index():
    return render_template("index.html", v=int(os.path.getmtime(os.path.join(app.static_folder, "app.js"))))


@app.get("/healthz")
def healthz():
    return "ok"


@app.get("/api/state")
def state():
    snap = STORE.snapshot()
    if snap["data"] is None:
        return _json({"ready": False, "error": snap["error"]})
    key = (snap["version"], pd.Timestamp.now(tz="UTC").floor("h"))
    with _lock:
        if _cache["key"] != key:
            try:
                _cache["body"] = V.build_state(snap); _cache["key"] = key
            except Exception as e:                                   # never break the page: keep the last good state
                print("WARNING web: build_state failed:", repr(e), flush=True)
                if _cache["body"] is None:
                    return _json({"ready": False, "error": f"{type(e).__name__}: {str(e)[:160]}"})
        body = _cache["body"]
    return _json(body)


def _need_data():
    snap = STORE.snapshot()
    return snap if snap["data"] is not None else None


@app.get("/api/forecast_chart")
def forecast_chart():
    snap = _need_data()
    return _json({"fig": V.forecast_chart(snap, request.args.get("metric", "temperature_c")) if snap else None})


@app.get("/api/eda")
def eda():
    snap = _need_data()
    return _json(V.clean(V.eda(snap, request.args.get("metric", "aqi"))) if snap else {"empty": True})


@app.get("/api/explain")
def explain():
    if request.args.get("metric") is None:
        return _json({"index": V.explain_index()})
    return _json({"data": V.explain(request.args["metric"])})


@app.get("/api/drift/compare")
def drift_compare():
    snap = _need_data()
    return _json({"fig": V.drift_compare(snap, request.args.get("feature", "")) if snap else None})


@app.get("/api/drift/rolling")
def drift_rolling():
    snap = _need_data()
    return _json({"fig": V.drift_rolling(snap, request.args.get("metric", "")) if snap else None})


@app.post("/api/alerts/check")
def alerts_check():
    """Run the fixed rules over every hour of the next 24 h for all six metrics, write advice for three audiences
    (LLM with template fallback) and save new alerts to the alert journal (alert_log)."""
    snap = _need_data()
    if snap is None:
        return _json({"ok": False, "message": "Data is still loading."}, 503)
    with _lock:
        if time.time() - _check["at"] < 45 and _check["result"] is not None:      # protects the LLM quota
            return _json(_check["result"])
    D = snap["data"]; led = T.norm_ledger(D["ledger"])
    if led.empty:
        return _json({"ok": False, "message": "No forecast yet."})
    now = pd.Timestamp.now(tz="UTC")
    G = V.grid24(led, now.floor("h")); path = V.path24(G)
    from alert_agent import run_alerts, template_alerts
    try:
        alerts, call_rows = run_alerts({}, path)
    except Exception as e:
        print("WARNING web: alert agent failed, using templates:", repr(e), flush=True)
        alerts, call_rows = template_alerts({}, path), []
    result = {"ok": True, "checked_at": T.when(now), "logged": False, "alerts": [], "message": ""}
    if not alerts:
        result["message"] = "All clear. No metric reaches an alert level in the next 24 hours."
    else:
        result["alerts"] = V.clean(V.alert_cards(alerts, None))
        prev = D["alerts"]
        same = False
        if prev is not None and not prev.empty:
            last = prev[prev["timestamp"] >= now - pd.Timedelta(hours=3)]
            if len(last):
                same = {(a["metric"], a["level"]) for a in alerts} <= set(zip(last["metric"], last["level"]))
        if same:
            result["message"] = "These alerts are already in the alert journal."
        else:
            try:
                from call_log import log_alerts, log_calls
                fs = STORE.fs()
                issued = now.floor("s"); target = G["aqi"].index[-1]
                log_alerts(fs, issued, target, alerts)
                if call_rows:
                    log_calls(fs, call_rows)
                rows = [{"alert_id": f"{issued.strftime('%Y%m%dT%H%M%S')}_{a['metric']}", "timestamp": issued, "target_time": str(target), **a} for a in alerts]
                STORE.add_alert_rows(rows)
                result["logged"] = True; result["message"] = "Saved to the alert journal."
            except Exception as e:
                print("WARNING web: could not write alert journal:", repr(e), flush=True)
                result["message"] = "Alerts found, but they could not be saved to the journal."
    with _lock:
        _check.update(at=time.time(), result=result)
    return _json(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
