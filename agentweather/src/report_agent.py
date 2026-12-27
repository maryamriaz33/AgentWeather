import json, re
import pandas as pd
from llm import call_llm

SYSTEM = ("You are a local news weather presenter for Karachi. Write a short news-style forecast. "
          "Use ONLY the numbers given in the facts, exactly as written. Do not add other numbers, dates or places. "
          "Do not describe the temperature as hot, cold, heat or cool unless a heat or cold alert is active. "
          "Reply with JSON only.")
DIRS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
NOW_COLS = {"aqi": "aqi", "temp": "temp_owm", "humidity": "humidity_owm", "uv": "uv_index", "wind_kmh": "wind_speed"}

def _compass(deg):
    return DIRS[int(((deg % 360) + 22.5) // 45) % 8]

def _prob(v):
    return v / 100 if v is not None and v > 1 else v

def build_facts(forecast, alerts, hist=None, path=None):
    f = forecast
    facts = {"aqi": round(f["aqi"]), "temperature_c": round(f["temperature_c"], 1),
             "humidity_pct": round(f["humidity_pct"]), "uv_index": round(f["uv_index"], 1),
             "wind_speed_kmh": round(f["wind_speed_ms"] * 3.6), "wind_from": _compass(f["wind_direction_deg"]),
             "rain_chance_pct": round(100 * _prob(f["rain_probability"])),
             "rain_mm_per_hour": round(f["precip_mm"], 1)}
    if path:
        fs_ = [p["forecast"] for p in path]
        facts["next_24h"] = {"temp_high_c": round(max(x["temperature_c"] for x in fs_), 1), "temp_low_c": round(min(x["temperature_c"] for x in fs_), 1),
                             "aqi_peak": round(max(x["aqi"] for x in fs_)), "uv_peak": round(max(x["uv_index"] for x in fs_), 1),
                             "wind_peak_kmh": round(max(x["wind_speed_ms"] for x in fs_) * 3.6),
                             "rain_chance_peak_pct": round(100 * max(_prob(x["rain_probability"]) for x in fs_)),
                             "humidity_peak_pct": round(max(x["humidity_pct"] for x in fs_))}
    if hist is not None and len(hist):
        row, now = hist.iloc[-1], {}
        for k, c in NOW_COLS.items():
            if c in row and pd.notna(row[c]):
                v = float(row[c]) * 3.6 if k == "wind_kmh" else float(row[c])
                now[k] = round(v) if k in ("aqi", "humidity", "wind_kmh") else round(v, 1)
        facts["right_now"] = now
    facts["active_alerts"] = [f"{a['metric']} ({a['level']}): {a['rule']}" for a in alerts]
    return facts

def _numbers(text):
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)}

def allowed_numbers(facts, alerts):
    nums = {24.0}
    def walk(v):
        if isinstance(v, dict): [walk(x) for x in v.values()]
        elif isinstance(v, (int, float)): nums.add(float(v))
    walk(facts)
    for a in alerts:
        nums.add(float(a["threshold"])); nums.add(float(a["value"]))
        nums.update(_numbers(a["rule"]))
    nums.update(_numbers(" ".join(facts["active_alerts"])))
    return nums

def template_report(facts, alerts):
    head = (f"Alert: {alerts[0]['rule']} expected in Karachi tomorrow" if alerts
            else "Settled conditions expected in Karachi over the next day")
    n = facts.get("next_24h")
    if n:
        body = (f"Over the next 24 hours Karachi should see temperatures between {n['temp_low_c']} C and {n['temp_high_c']} C, humidity up to {n['humidity_peak_pct']}% "
                f"and winds up to {n['wind_peak_kmh']} km/h from the {facts['wind_from']}. The UV index may reach {n['uv_peak']} and the air quality index {n['aqi_peak']}. "
                f"The chance of rain peaks at {n['rain_chance_peak_pct']}%.")
        if alerts:
            body += " Active alerts: " + "; ".join(a["rule"] for a in alerts) + "."
        return {"headline": head, "body": body}
    body = (f"In 24 hours Karachi should see about {facts['temperature_c']} C with {facts['humidity_pct']}% humidity. "
            f"Winds will blow from the {facts['wind_from']} at {facts['wind_speed_kmh']} km/h, "
            f"the UV index is forecast at {facts['uv_index']} and the air quality index at {facts['aqi']}. "
            f"The chance of rain is {facts['rain_chance_pct']}%.")
    if alerts:
        body += " Active alerts: " + "; ".join(a["rule"] for a in alerts) + "."
    return {"headline": head, "body": body}

def run_report(forecast, alerts, hist=None, path=None):
    """Returns (report dict, call_rows). LLM text is accepted only if it parses and uses no unlisted numbers."""
    facts = build_facts(forecast, alerts, hist, path)
    prompt = ("Facts:\n" + json.dumps(facts) +
              '\n\nWrite JSON: {"headline":"<max 12 words>","body":"<3-4 sentences, plain language, '
              'mention the alerts if any>"}. Describe the next 24 hours using next_24h and compare with '
              "right_now when useful. Use numbers exactly as in the facts.")
    text, rows = call_llm("report", SYSTEM, prompt, json_mode=True)
    if text:
        try:
            d = json.loads(text)
            head, body = d["headline"].strip(), d["body"].strip()
            if not head or not body:
                raise ValueError("empty field")
            extra = _numbers(head + " " + body) - allowed_numbers(facts, alerts)
            if extra:
                raise ValueError(f"unverified numbers {sorted(extra)}")
            return {"headline": head, "body": body, "source": "llm"}, rows
        except Exception as e:
            rows[-1]["status"] = "failed"
            rows[-1]["response"] = f"rejected: {e} | " + text[:500]
    return {**template_report(facts, alerts), "source": "template"}, rows