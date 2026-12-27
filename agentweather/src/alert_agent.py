import json
import pandas as pd
from alert_rules import evaluate, evaluate_path, ADVICE
from llm import call_llm

SYSTEM = ("You write short weather and air-quality safety alerts for Karachi residents. "
          "Use ONLY the facts given. Do not invent numbers. Reply with JSON only.")

def _hour(ts):
    t = pd.Timestamp(ts)
    t = t.tz_convert("Asia/Karachi") if t.tzinfo else t
    return f"{t.hour % 12 or 12} {'am' if t.hour < 12 else 'pm'}"

def _prompt(alerts):
    lines = []
    for a in alerts:
        val = f"{a['value'] * 3.6:.0f} km/h" if a["metric"] == "wind_speed_ms" else f"{a['value']}"
        when = f", peaks around {_hour(a['target_time'])}" if a.get("target_time") else ""
        lines.append(f"- {a['metric']}: forecast {val}{when}, level {a['level']}, rule: {a['rule']}")
    return ("Worst expected hour in the next 24 hours for each triggered hazard:\n" + "\n".join(lines) +
            '\n\nReturn JSON: {"alerts":[{"metric":"<metric>","general_public":"<1 sentence>",'
            '"sensitive_groups":"<1 sentence>","outdoor_workers":"<1 sentence>"}]} '
            "with one entry per triggered metric, same metric names.")

def _template(a):
    g, s, w = ADVICE[a["metric"]]
    return {"general_public": g, "sensitive_groups": s, "outdoor_workers": w}

def _parse(text, alerts):
    data = json.loads(text)
    items = {i["metric"]: i for i in data["alerts"]}
    out = {}
    for a in alerts:
        i = items.get(a["metric"])
        if i and all(isinstance(i.get(k), str) and i[k].strip() for k in ("general_public", "sensitive_groups", "outdoor_workers")):
            out[a["metric"]] = {k: i[k].strip() for k in ("general_public", "sensitive_groups", "outdoor_workers")}
    return out

def fixed_alerts(forecast, path=None):
    """Rules only (no LLM). Levels and values always come from here."""
    return evaluate_path(path) if path else evaluate(forecast)

def template_alerts(forecast, path=None):
    alerts = fixed_alerts(forecast, path)
    for a in alerts:
        a.update(_template(a)); a["source"] = "template"
    return alerts

def run_alerts(forecast, path=None):
    """Returns (alerts, call_rows). Rules decide level and value; the LLM writes the advice for the three audiences,
    with the template text as fallback."""
    alerts = fixed_alerts(forecast, path)
    if not alerts:
        return [], []
    text, rows = call_llm("alert", SYSTEM, _prompt(alerts), json_mode=True)
    llm_text = {}
    if text:
        try:
            llm_text = _parse(text, alerts)
        except Exception as e:
            rows[-1]["status"] = "failed"
            rows[-1]["response"] = f"bad JSON: {e}"[:300] + " | " + text[:500]
    for a in alerts:
        t = llm_text.get(a["metric"])
        a.update(t if t else _template(a))
        a["source"] = "llm" if t else "template"
    return alerts, rows
