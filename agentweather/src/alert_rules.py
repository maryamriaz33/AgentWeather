"""Fixed hazard rules (public-health / WMO-style thresholds). The LLM never decides levels or values."""
ORDER = {"moderate": 1, "high": 2, "severe": 3}

RULES = {
    "aqi":           ("above", [(201, "severe", "Very unhealthy air (AQI >= 201)"),
                                (151, "high", "Unhealthy air (AQI >= 151)"),
                                (101, "moderate", "Unhealthy for sensitive groups (AQI >= 101)")]),
    "uv_index":      ("above", [(11, "severe", "Extreme UV (>= 11)"),
                                (8, "high", "Very high UV (>= 8)"),
                                (6, "moderate", "High UV (>= 6)")]),
    "wind_speed_ms": ("above", [(24.5, "severe", "Storm-force wind (>= 24.5 m/s)"),
                                (17.2, "high", "Gale-force wind (>= 17.2 m/s)"),
                                (10.8, "moderate", "Strong wind (>= 10.8 m/s)")]),
    "temperature_c": ("above", [(45, "severe", "Extreme heat (>= 45 C)"),
                                (40, "high", "Severe heat (>= 40 C)"),
                                (35, "moderate", "Hot (>= 35 C)")]),
    "humidity_pct":  ("above", [(95, "high", "Very high humidity (>= 95%)"),
                                (90, "moderate", "High humidity (>= 90%)")]),
    "rain_probability": ("above", [(0.8, "high", "Rain very likely (>= 80%)"),
                                   (0.5, "moderate", "Rain likely (>= 50%)")]),
    "precip_mm":     ("above", [(20, "severe", "Very heavy rain (>= 20 mm/h)"),
                                (7.6, "high", "Heavy rain (>= 7.6 mm/h)"),
                                (2.5, "moderate", "Moderate rain (>= 2.5 mm/h)")]),
}
LOW_TEMP = [(0, "high", "Freezing (<= 0 C)"), (5, "moderate", "Cold (<= 5 C)")]

ADVICE = {  # template fallback text: (general, sensitive, outdoor workers)
    "aqi": ("Reduce long outdoor activity; keep windows closed.",
            "Children, elderly and people with asthma or heart disease should stay indoors and keep medication at hand.",
            "Wear an N95 mask and take frequent breaks indoors."),
    "uv_index": ("Use sunscreen, sunglasses and a hat; seek shade at midday.",
                 "Children and fair-skinned people should limit direct sun.",
                 "Cover up, reapply sunscreen and rest in shade."),
    "wind_speed_ms": ("Secure loose objects and take care when driving.",
                      "People with respiratory conditions should avoid dusty, windy areas.",
                      "Avoid work at height and near unsecured structures."),
    "temperature_c": ("Drink water often and avoid the afternoon sun.",
                      "Elderly people and children should stay in cool places.",
                      "Schedule heavy work for cooler hours and take shaded breaks."),
    "humidity_pct": ("Conditions may feel muggy; stay hydrated.",
                     "Heat stress risk is higher for elderly people and children.",
                     "Take more frequent rest breaks."),
    "rain_probability": ("Carry an umbrella and allow extra travel time.",
                         "Take care on wet surfaces.",
                         "Protect equipment and plan for wet conditions."),
    "precip_mm": ("Expect wet roads and possible local flooding.",
                  "Avoid travel through flooded areas.",
                  "Pause outdoor and electrical work where water pools."),
}

def _prob(v):
    return v / 100 if v is not None and v > 1 else v

def evaluate(forecast):
    out = []
    for metric, (_, tiers) in RULES.items():
        v = forecast.get(metric)
        if metric == "rain_probability":
            v = _prob(v)
        if v is None or v != v:
            continue
        hit = next(((t, lvl, lab) for t, lvl, lab in tiers if v >= t), None)
        if hit is None and metric == "temperature_c":
            hit = next(((t, lvl, lab) for t, lvl, lab in LOW_TEMP if v <= t), None)
        if hit:
            out.append({"metric": metric, "level": hit[1], "value": round(float(v), 2),
                        "threshold": hit[0], "rule": hit[2]})
    out.sort(key=lambda a: -ORDER[a["level"]])
    return out