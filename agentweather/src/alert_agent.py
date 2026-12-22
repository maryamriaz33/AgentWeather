import json
from alert_rules import evaluate, ADVICE
from llm import call_llm

SYSTEM = ("You write short weather and air-quality safety alerts for Karachi residents. "
          "Use ONLY the facts given. Do not invent numbers. Reply with JSON only.")

def _prompt(forecast, alerts):
    lines = [f"- {a['metric']}: forecast {a['value']}, level {a['level']}, rule: {a['rule']}" for a in alerts]
    return ("Forecast for the next 24 hours at the target hour:\n" + json.dumps(forecast) +
            "\n\nTriggered rules:\n" + "\n".join(lines) +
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

def run_alerts(forecast):
    alerts = evaluate(forecast)
    if not alerts:
        return [], []
    text, rows = call_llm("alert", SYSTEM, _prompt(forecast, alerts), json_mode=True)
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