"""Turns the stored tables into the JSON the page shows. Pure functions, no Flask, no Streamlit."""
import json
import math
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import transforms as T
from alert_rules import ORDER, RULES, ADVICE, evaluate_path

HERE = os.path.dirname(os.path.abspath(__file__))
EXPLAIN_DIR = os.path.join(HERE, "explain")
KMH = 3.6
BLUE, SKY, AMBER, MINT, INK, MUTED = "#5AA9FF", "#9CC7FF", "#FFB454", "#5FD3A6", "#E8F0FF", "#8EA3C4"

# key, label, unit, feature column, scale (stored unit -> shown unit)
SIX = [("aqi", "Air quality", "AQI", "aqi", 1.0), ("temperature_c", "Temperature", "°C", "temp_owm", 1.0),
       ("precip", "Precipitation", "mm/h", "precip_mm", 1.0), ("humidity_pct", "Humidity", "%", "humidity_owm", 1.0),
       ("uv_index", "UV index", "", "uv_index", 1.0), ("wind_speed_ms", "Wind speed", "km/h", "wind_speed", 3.6)]
SPEC = {m[0]: m for m in SIX}
LEDGER_KEY = {"precip": "precip_mm"}
NAMES = {"aqi": "Air quality", "temperature_c": "Temperature", "humidity_pct": "Humidity", "uv_index": "UV index", "wind_speed_ms": "Wind speed",
         "rain_probability": "Chance of rain", "precip_mm": "Rain amount", "precip": "Precipitation"}


# ------------------------------------------------------------------ helpers
def clean(o):
    """Anything pandas/numpy -> plain JSON (NaN becomes null)."""
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (pd.Timestamp,)): return o.isoformat()
    if isinstance(o, (np.bool_, bool)): return bool(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (float, np.floating)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if o is pd.NaT or o is None: return None
    if isinstance(o, np.ndarray): return clean(o.tolist())
    return o


def L(x):
    """Array/Series -> plain list with NaN as None (keeps Plotly JSON free of binary arrays)."""
    out = []
    for v in (x if isinstance(x, list) else pd.Series(x).tolist()):
        if v is None or v is pd.NaT or (isinstance(v, float) and math.isnan(v)): out.append(None)
        elif isinstance(v, pd.Timestamp): out.append(v.isoformat())
        else: out.append(v.item() if isinstance(v, np.generic) else v)
    return out


def fig_json(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=6, r=6, t=8, b=6), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#C9D6EA", size=13, family="Inter, Segoe UI, system-ui, sans-serif"), legend=dict(orientation="h", y=1.14, x=0),
                      hoverlabel=dict(bgcolor="#16223A", bordercolor="#2B3D5F", font=dict(color="#FFFFFF")))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.07)", zeroline=False, linecolor="rgba(255,255,255,.14)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.07)", zeroline=False, linecolor="rgba(255,255,255,.14)")
    return json.loads(fig.to_json())


def hour_label(ts):
    ts = T.to_pkt(ts)
    return f"{ts.hour % 12 or 12} {'am' if ts.hour < 12 else 'pm'}"


def num(v, d=1):
    return None if v is None or pd.isna(v) else round(float(v), d)


def first_sentences(text, n=3):
    parts = re.split(r"(?<=[.!?])\s+", str(text or "").strip())
    return " ".join(parts[:n])


# ------------------------------------------------------------------ weather condition and icon
def condition(live, row):
    """(text, emoji) for the weather right now, matching the time of day."""
    code, cloud, night, precip = None, None, None, 0.0
    if live:
        code, cloud, night, precip = live.get("code"), live.get("cloud"), live.get("night"), live.get("precip") or 0.0
    elif row is not None:
        cloud = row.get("clouds")
    if night is None:
        night = T.is_night(pd.Timestamp.now(tz="UTC"))
    icon = T.sky_icon(code, night, cloud, precip)
    c = None if code is None else int(code)
    if c is None:
        c = 0 if cloud is None or cloud < 30 else (2 if cloud < 70 else 3)
        if precip and precip >= 0.5: c = 61
    if c == 0: txt = "Clear night" if night else "Sunny"
    elif c in (1, 2): txt = "Partly cloudy"
    elif c == 3: txt = "Cloudy"
    elif c in (45, 48): txt = "Haze or fog"
    elif 51 <= c <= 57: txt = "Drizzle"
    elif 61 <= c <= 67 or 80 <= c <= 82: txt = "Rain"
    elif c >= 95: txt = "Thunderstorm"
    elif 71 <= c <= 77: txt = "Snow"
    else: txt = "Cloudy"
    return txt, icon


def uv_cat(v):
    if v is None: return ""
    return "Low" if v < 3 else "Moderate" if v < 6 else "High" if v < 8 else "Very high" if v < 11 else "Extreme"


def wind_cat(kmh):
    return "Calm" if kmh < 12 else "Light breeze" if kmh < 29 else "Moderate wind" if kmh < 50 else "Strong wind" if kmh < 75 else "Gale"


def hum_cat(h):
    return "Dry" if h < 30 else "Comfortable" if h < 60 else "Humid" if h < 80 else "Very humid"


# ------------------------------------------------------------------ forecast grid
def grid24(led, now):
    out = {}
    for key, label, unit, col, sc in SIX:
        v, miss = T.next24_grid(led, LEDGER_KEY.get(key, key), now)
        out[key] = v * sc
    rp, _ = T.next24_grid(led, "rain_probability", now)
    out["rain_probability"] = rp * 100 if rp.max() <= 1 else rp
    return out


def measured(feats, fill, col, sc, grid):
    s = feats[col].reindex(grid) if not feats.empty and col in feats.columns else pd.Series(np.nan, index=grid)
    if len(fill) and col in fill.columns:
        s = s.fillna(fill[col].reindex(grid))
    return s * sc


# ------------------------------------------------------------------ alerts
def path24(G):
    """One forecast dict per hour of the next 24 h, in the units the alert rules use."""
    return [{"target_time": ts, "forecast": {
        "aqi": G["aqi"][ts], "temperature_c": G["temperature_c"][ts], "humidity_pct": G["humidity_pct"][ts], "uv_index": G["uv_index"][ts],
        "wind_speed_ms": G["wind_speed_ms"][ts] / KMH, "rain_probability": G["rain_probability"][ts] / 100, "precip_mm": G["precip"][ts]}} for ts in G["aqi"].index]


def hazards(G):
    """Fixed rules over every hour of the next 24 h, all six metrics. Returns (alerts list, per-metric rows)."""
    path = path24(G)
    hit = {a["metric"]: a for a in evaluate_path(path)}
    rows = []
    for key, label, unit, col, sc in SIX:
        ms = ["rain_probability", "precip_mm"] if key == "precip" else [key]
        h_ = [hit[m] for m in ms if m in hit]
        top = max(h_, key=lambda a: ORDER[a["level"]]) if h_ else None
        s = G[key]
        peak = "–" if s.isna().all() else (f"{s.min():.0f} to {s.max():.0f} °C" if key == "temperature_c" else f"{s.max():.1f} {unit}".strip())
        rows.append({"key": key, "label": label, "peak": peak, "level": top["level"] if top else "safe", "rule": top["rule"] if top else "No hazard threshold reached",
                     "at": hour_label(top["target_time"]) if top else ""})
    return list(hit.values()), rows


def advice_for(a, journal):
    """Advice for one alert: the newest journal entry for that metric and level, otherwise the fixed template text."""
    if journal is not None and not journal.empty:
        j = journal[(journal["metric"] == a["metric"]) & (journal["level"] == a["level"])]
        if len(j):
            r = j.sort_values("timestamp").iloc[-1]
            if all(isinstance(r.get(k), str) and r.get(k) for k in ("general_public", "sensitive_groups", "outdoor_workers")):
                return {"general_public": r["general_public"], "sensitive_groups": r["sensitive_groups"], "outdoor_workers": r["outdoor_workers"], "source": str(r.get("source", ""))}
    g, s, w = ADVICE[a["metric"]]
    return {"general_public": g, "sensitive_groups": s, "outdoor_workers": w, "source": "template"}


def alert_cards(alerts, journal):
    out = []
    for a in alerts:
        v = a["value"] * KMH if a["metric"] == "wind_speed_ms" else (a["value"] * 100 if a["metric"] == "rain_probability" and a["value"] <= 1 else a["value"])
        unit = {"wind_speed_ms": "km/h", "temperature_c": "°C", "humidity_pct": "%", "rain_probability": "%", "precip_mm": "mm/h"}.get(a["metric"], "")
        out.append({"metric": a["metric"], "name": NAMES.get(a["metric"], a["metric"]), "level": a["level"], "value": f"{v:.0f} {unit}".strip() if a["metric"] != "uv_index" else f"{v:.1f}",
                    "at": hour_label(a["target_time"]) if a.get("target_time") else "", "rule": a["rule"],
                    **({k: a[k] for k in ("general_public", "sensitive_groups", "outdoor_workers")} | {"source": a.get("source", "")} if "general_public" in a else advice_for(a, journal))})
    return out


# ------------------------------------------------------------------ state: everything the page needs at once
def build_state(snap):
    D, live, fill = snap["data"], snap["live"], snap["fill"]
    feats, led = D["features"], T.norm_ledger(D["ledger"])
    alerts_df, reports, calls, drift, models = D["alerts"], D["reports"], D["calls"], D["drift"], D["models"]
    now = pd.Timestamp.now(tz="UTC").floor("h")
    last_row = feats.iloc[-1] if not feats.empty else None
    issued, fc, src = T.latest_forecast(led)

    st = {"ready": True, "version": snap["version"], "loaded_at": snap["loaded_at"].isoformat() if snap["loaded_at"] else None, "error": snap["error"]}
    st["stale"] = bool(not feats.empty and now - feats.index[-1].floor("h") > pd.Timedelta(hours=3))
    st["newest"] = T.when(feats.index[-1]) if not feats.empty else None
    st["side"] = sidebar(live, last_row, now)

    if issued is None:
        st["forecast"] = None
        st["hazards"], st["alerts"] = [], []
        G = None
    else:
        G = grid24(led, now)
        st["forecast"] = forecast_block(G, live, feats, fill, led, now, last_row)
        active, hz = hazards(G)
        st["hazards"] = hz
        st["alerts"] = alert_cards(active, alerts_df)
    st["journal"] = journal_rows(alerts_df)
    st["report"] = report_block(reports, st["alerts"])
    st["drift"] = drift_block(drift, feats, led, models, calls)
    st["calls"] = calls_block(calls)
    st["badges"] = {"alerts": len(st["alerts"]), "drift": (st["drift"] or {}).get("badge", "")}
    return clean(st)


def sidebar(live, row, now):
    txt, icon = condition(live, row)
    get = lambda k, alt: (live or {}).get(k) if (live or {}).get(k) is not None else alt
    temp = get("temp", row["temp_owm"] if row is not None else None)
    hum = get("humidity", row["humidity_owm"] if row is not None else None)
    cloud = get("cloud", row["clouds"] if row is not None and "clouds" in row else None)
    uv = get("uv", row["uv_index"] if row is not None else None)
    aqi = get("aqi", row["aqi"] if row is not None else None)
    wind = get("wind", row["wind_speed"] if row is not None else None)
    t = (live or {}).get("time") or (row.name if row is not None else None)
    return {"temp": num(temp), "feels": num((live or {}).get("feels")), "humidity": num(hum, 0), "cloud": num(cloud, 0), "uv": num(uv), "uv_cat": uv_cat(uv),
            "aqi": num(aqi, 0), "aqi_cat": T.aqi_cat(aqi)[0] if aqi is not None and not pd.isna(aqi) else "", "wind": num(wind * KMH, 0) if wind is not None else None,
            "condition": txt, "icon": icon, "source": (live or {}).get("source", "Latest stored reading"), "measured": T.when(t) if t is not None else ""}


def forecast_block(G, live, feats, fill, led, now, row):
    side = sidebar(live, row, now)
    cur = {"aqi": side["aqi"], "temperature_c": side["temp"], "precip": num((live or {}).get("precip", row.get("precip_mm") if row is not None else None)),
           "humidity_pct": side["humidity"], "uv_index": side["uv"], "wind_speed_ms": side["wind"]}
    cards = []
    for key, label, unit, col, sc in SIX:
        s = G[key]; v = cur.get(key)
        sub = {"aqi": T.aqi_cat(v)[0] if v is not None else "", "temperature_c": f"Feels like {side['feels']:.0f} °C" if side["feels"] is not None else "",
               "precip": "Dry" if not v else "Raining", "humidity_pct": hum_cat(v) if v is not None else "", "uv_index": uv_cat(v) if v is not None else "",
               "wind_speed_ms": wind_cat(v) if v is not None else ""}[key]
        if s.isna().all(): rng = "not available"
        elif key == "temperature_c": rng = f"{s.min():.0f} to {s.max():.0f}"
        else: rng = f"up to {s.max():.1f}" if key in ("precip", "uv_index") else f"up to {s.max():.0f}"
        cards.append({"key": key, "label": label, "unit": unit, "value": v, "sub": sub, "next": f"Next 24 h: {rng}"})
    strip = []
    for ts in G["aqi"].index:
        f = {"rain_probability": G["rain_probability"][ts], "precip_mm": G["precip"][ts], "wind_speed_ms": G["wind_speed_ms"][ts] / KMH, "aqi": G["aqi"][ts], "uv_index": G["uv_index"][ts]}
        f["rain_probability"] = f["rain_probability"] / 100
        strip.append({"t": hour_label(ts), "icon": T.forecast_icon(f, ts), "temp": num(G["temperature_c"][ts], 0), "wind": num(G["wind_speed_ms"][ts], 0), "rain": num(G["rain_probability"][ts], 0)})
    # table: past 24 h measured, next 24 h forecast
    past = pd.date_range(now - pd.Timedelta(hours=23), now, freq="h", tz="UTC")
    cols = {k: measured(feats, fill, SPEC[k][3], SPEC[k][4], past) for k in SPEC}
    rows = []
    for ts in past:
        rows.append({"hour": f"{hour_label(ts)}, {T.day(ts)}", "kind": "Measured", "aqi": num(cols["aqi"][ts], 0), "temp": num(cols["temperature_c"][ts]), "rain_mm": num(cols["precip"][ts]),
                     "rain_pct": None, "hum": num(cols["humidity_pct"][ts], 0), "uv": num(cols["uv_index"][ts]), "wind": num(cols["wind_speed_ms"][ts], 0), "now": bool(ts == now)})
    for ts in G["aqi"].index:
        rows.append({"hour": f"{hour_label(ts)}, {T.day(ts)}", "kind": "Forecast", "aqi": num(G["aqi"][ts], 0), "temp": num(G["temperature_c"][ts]), "rain_mm": num(G["precip"][ts]),
                     "rain_pct": num(G["rain_probability"][ts], 0), "hum": num(G["humidity_pct"][ts], 0), "uv": num(G["uv_index"][ts]), "wind": num(G["wind_speed_ms"][ts], 0), "now": False})
    return {"cards": cards, "strip": strip, "table": rows}


def forecast_chart(snap, key):
    D = snap["data"]; feats, led = D["features"], T.norm_ledger(D["ledger"]); fill = snap["fill"]
    now = pd.Timestamp.now(tz="UTC").floor("h")
    if key not in SPEC or led.empty:
        return None
    G = grid24(led, now)
    k_, label, unit, col, sc = SPEC[key]
    grid = pd.date_range(now - pd.Timedelta(hours=23), now, freq="h", tz="UTC")
    meas = measured(feats, fill, col, sc, grid)
    pr = led[led["metric"] == LEDGER_KEY.get(key, key)].drop_duplicates("target_time", keep="last").set_index("target_time")["value"] * sc
    fut = G[key]
    fig = go.Figure()
    if key == "aqi":
        for lo_, hi_, nm, em, colr in T.AQI_BANDS[:5]:
            fig.add_hrect(y0=lo_, y1=hi_, fillcolor="rgba(255,255,255,0.025)", line_width=0, layer="below")
    fig.add_scatter(x=L(T.naive_pkt(grid)), y=L(meas), name="Measured", mode="lines", line=dict(color=BLUE, width=3, shape="spline"), fill="tozeroy" if key != "temperature_c" else None,
                    fillcolor="rgba(90,169,255,0.10)", hovertemplate="%{x|%-I %p, %a}<br>%{y:.1f}<extra>Measured</extra>")
    fig.add_scatter(x=L(T.naive_pkt(grid)), y=L(pr.reindex(grid)), name="Predicted 24 h earlier", mode="markers", marker=dict(color=SKY, size=6, opacity=0.8),
                    hovertemplate="%{x|%-I %p, %a}<br>%{y:.1f}<extra>Predicted</extra>")
    fig.add_scatter(x=L(T.naive_pkt(fut.index)), y=L(fut), name="Forecast", mode="lines+markers", line=dict(color=AMBER, width=3, shape="spline"), marker=dict(size=5),
                    hovertemplate="%{x|%-I %p, %a}<br>%{y:.1f}<extra>Forecast</extra>")
    if key == "precip":
        fig.add_scatter(x=L(T.naive_pkt(G["rain_probability"].index)), y=L(G["rain_probability"]), name="Rain chance %", mode="lines", yaxis="y2", line=dict(color=MINT, width=2, shape="spline"),
                        hovertemplate="%{x|%-I %p}<br>%{y:.0f}%<extra>Rain chance</extra>")
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Rain chance %", range=[0, 100], showgrid=False))
    nx = T.naive_pkt(now).isoformat()
    fig.add_shape(type="line", x0=nx, x1=nx, y0=0, y1=1, yref="paper", line=dict(color="rgba(255,255,255,.35)", dash="dash"))
    fig.update_xaxes(dtick=3 * 3600000, tickformat="%-I %p")
    fig.update_yaxes(title=f"{label} {unit}".strip()); fig.update_layout(hovermode="x unified")
    return fig_json(fig, 380)


# ------------------------------------------------------------------ alert journal and report
def journal_rows(alerts):
    if alerts is None or alerts.empty:
        return []
    hh = alerts.sort_values("timestamp", ascending=False).head(100)
    return [{"when": T.when(r["timestamp"]), "name": NAMES.get(r["metric"], r["metric"]), "level": r["level"], "rule": r["rule"], "public": r.get("general_public", "")} for _, r in hh.iterrows()]


def report_block(reports, alert_cards_):
    top = None
    if alert_cards_:
        top = max(alert_cards_, key=lambda a: ORDER[a["level"]])
        top = {k: top[k] for k in ("name", "level", "value", "at", "rule", "general_public")}
    cur, earlier = None, []
    if reports is not None and not reports.empty:
        rr = reports.sort_values("timestamp", ascending=False).reset_index(drop=True)
        r = rr.iloc[0]
        cur = {"headline": r["headline"], "body": first_sentences(r["body"]), "when": T.when(r["timestamp"]), "source": str(r.get("source", ""))}
        earlier = [{"headline": rr.loc[i, "headline"], "body": first_sentences(rr.loc[i, "body"]), "when": T.when(rr.loc[i, "timestamp"])} for i in range(1, min(len(rr), 9))]
    return {"alert": top, "report": cur, "earlier": earlier}


# ------------------------------------------------------------------ drift and agent calls
STATE_TXT = {"normal": "Normal", "drift": "Drift detected", "insufficient_data": "Not enough data"}
MSTATE = {"stable": "Stable", "watch": "Watch", "drift": "Drift", "insufficient_data": "Collecting data", "no_validation": "No validation error"}
MKEYS = [("aqi", "Air quality", "", 1.0), ("temperature_c", "Temperature", "°C", 1.0), ("humidity_pct", "Humidity", "%", 1.0), ("uv_index", "UV index", "", 1.0), ("wind_speed_ms", "Wind speed", "km/h", 3.6)]
MODEL_OF = T.MODEL_OF


def pair_text(a_, b_, kk=1.0):
    return f"{a_ * kk:.2f} / {b_ * kk:.2f}" if a_ is not None and b_ is not None else "–"


def drift_block(drift, feats, led, models, calls):
    if drift is None or drift.empty:
        return {"empty": True, "badge": ""}
    last = drift.iloc[-1]; det = T.parse_details(last["details"]); ds, ms = T.drift_status(last); meta = det.get("meta", {})
    scores = T.feature_scores(last["details"]); md = det.get("model", {}); th = det.get("thresholds", {})
    out = {"empty": False, "data_state": ds, "model_state": ms, "data_txt": STATE_TXT[ds], "model_txt": STATE_TXT[ms],
           "drifted": f"{int(last['n_drifted'])} of {len(scores)}" if len(scores) else "–", "last": T.when(last["timestamp"]), "action": str(last["action"]),
           "badge": "Drift" if "drift" in (ds, ms) else ""}
    out["psi_fig"], out["scores"], out["features"] = None, [], []
    if not scores.empty:
        fig = go.Figure(go.Bar(x=L(scores["Feature"]), y=L(scores["PSI"]), marker_color=[AMBER if x else BLUE for x in scores["Drifted"]], name="PSI",
                               customdata=np.array(scores[["KS p-value"]].to_numpy(dtype=float)).tolist(), hovertemplate="%{x}<br>PSI %{y:.2f}<br>KS p-value %{customdata[0]:.3g}<extra></extra>"))
        fig.add_trace(go.Scatter(x=L(scores["Feature"]), y=L(scores["Drift threshold"]), mode="markers", name="Threshold", marker=dict(symbol="line-ew", size=26, line=dict(width=3, color="#E8F0FF")),
                                 hovertemplate="%{x}<br>threshold %{y:.2f}<extra></extra>"))
        fig.update_yaxes(type="log", title="PSI"); fig.update_layout(hovermode="closest")
        out["psi_fig"] = fig_json(fig, 300)
        out["scores"] = [{"feature": r["Feature"], "psi": num(r["PSI"], 2), "thr": num(r["Drift threshold"], 2), "ks": None if pd.isna(r["KS p-value"]) else f"{r['KS p-value']:.3g}", "drifted": bool(r["Drifted"])} for _, r in scores.iterrows()]
        out["features"] = [{"key": r["key"], "label": r["Feature"]} for _, r in scores.iterrows()]
    rows = []
    for key, label, unit, kk in MKEYS:
        v = md.get(key)
        if not v: continue
        n_, need = v.get("points", 0), v.get("needed", 24)
        row = {"name": label + (f" ({unit})" if unit else ""), "status": v.get("status"), "status_txt": MSTATE.get(v.get("status"), "Older check"), "checked": f"{n_}" if n_ >= need else f"{n_} of {need}", "errors": "–", "ratio": "–"}
        if "recent_rmse" in v:
            row.update({"errors": pair_text(v["recent_rmse"], v["valid_rmse"], kk), "ratio": f"{v['ratio']:.2f}"})
        rows.append(row)
    rv = md.get("rain_probability")
    if rv:
        rows.append({"name": "Chance of rain (Brier)", "status": rv.get("status"), "status_txt": MSTATE.get(rv.get("status"), "–"), "checked": f"{rv.get('points', 0)} forecasts, {rv.get('events', 0)} rainy hours",
                     "errors": pair_text(rv.get("recent_brier"), rv.get("valid_brier")), "ratio": f"{rv['ratio']:.2f}" if rv.get("ratio") is not None else "–"})
    out["model_rows"] = rows
    out["rule"] = (f"Drift = 72-hour RMSE at least {th.get('ratio_rmse', 1.5)}x the validation RMSE and MAE at least {th.get('ratio_mae', 1.3)}x, with 24 or more forecasts checked. "
                   f"Retraining starts after {th.get('persist', 3)} hourly checks in a row.")
    out["rolling"] = [{"key": m_[0], "label": m_[1]} for m_ in MKEYS if len(T.matured_pairs(led, feats, m_[0])) >= 24]
    # features drifted over time (only checks made with the current rules)
    dd = drift.copy(); dd["has"] = dd["details"].map(lambda x: "status" in T.parse_details(x)); dd["state"] = dd.apply(lambda r_: T.drift_status(r_)[0], axis=1)
    dd = dd[dd["has"] & (dd["state"] != "insufficient_data")].copy()
    out["over_time"] = None
    if len(dd) >= 2:
        dd["t"] = pd.to_datetime(dd["timestamp"], utc=True).dt.floor("h"); dd["n_drifted"] = pd.to_numeric(dd["n_drifted"], errors="coerce")
        dd = dd.sort_values("timestamp").groupby("t", as_index=False).last()
        fig = go.Figure(go.Scatter(x=L(T.naive_pkt(dd["t"])), y=L(dd["n_drifted"]), mode="lines+markers", line=dict(color=BLUE, width=3, shape="spline"), marker=dict(size=7)))
        fig.add_hline(y=max(3, math.ceil(0.3 * max(len(scores), 1))), line_dash="dash", line_color="rgba(255,255,255,.35)", annotation_text="drift level")
        fig.update_yaxes(title="Features", rangemode="tozero"); fig.update_xaxes(tickformat="%-I %p<br>%a %-d"); fig.update_layout(showlegend=False)
        out["over_time"] = fig_json(fig, 240)
    ev = drift.copy(); ev["ds"], ev["ms"] = zip(*ev.apply(T.drift_status, axis=1))
    ev = ev[(ev["triggered"] == True) | (ev["ds"] == "drift") | (ev["ms"] == "drift")].sort_values("timestamp", ascending=False).head(20)
    out["events"] = [{"when": T.when(r["timestamp"]), "data": STATE_TXT[r["ds"]], "model": STATE_TXT[r["ms"]], "features": int(r["n_drifted"]) if pd.notna(r["n_drifted"]) else 0, "action": str(r["action"])} for _, r in ev.iterrows()]
    out["validation"] = validation_rows(models)
    out["live_check"] = live_check_rows(led, feats, models)
    return out


def drift_compare(snap, feature):
    D = snap["data"]; feats, drift = D["features"], D["drift"]
    if feats.empty or feature not in feats.columns:
        return None
    meta = T.parse_details(drift.iloc[-1]["details"]).get("meta", {}) if not drift.empty else {}
    if meta.get("ref_end") and meta.get("cur_start"):
        ref_end, cur_start = pd.Timestamp(meta["ref_end"]), pd.Timestamp(meta["cur_start"])
    else:                                              # older checks did not store the ranges: last 7 days against everything before
        cur_start = feats.index[-1] - pd.Timedelta(hours=168); ref_end = cur_start
    ref = feats.loc[feats.index <= ref_end, feature].dropna(); cur = feats.loc[feats.index >= cur_start, feature].dropna()
    if len(ref) < 10 or len(cur) < 10:
        return None
    kx = KMH if feature == "wind_speed" else 1.0
    h = go.Figure()
    h.add_histogram(x=L(ref * kx), name="Training", histnorm="probability density", marker_color=SKY, opacity=0.65)
    h.add_histogram(x=L(cur * kx), name="Live, last 7 days", histnorm="probability density", marker_color=AMBER, opacity=0.65)
    h.update_layout(barmode="overlay", hovermode="closest"); h.update_xaxes(title=T.FRIENDLY.get(feature, feature) + (" (km/h)" if kx != 1 else ""))
    return fig_json(h, 280)


def drift_rolling(snap, key):
    import pairs
    D = snap["data"]; feats, led, models = D["features"], T.norm_ledger(D["ledger"]), D["models"]
    if key not in MODEL_OF:
        return None
    pr = T.matured_pairs(led, feats, key)
    if len(pr) < 24:
        return None
    ro = pairs.rolling_series(pr, 24); kk = T.k(key)
    reg = models[models["model"] == MODEL_OF[key]] if not models.empty and "model" in models.columns else pd.DataFrame()
    vr = float(reg.iloc[0]["rmse"]) * kk if len(reg) and pd.notna(reg.iloc[0].get("rmse")) else None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=L(T.naive_pkt(ro.index)), y=L(ro["rmse"]), name="Rolling RMSE", line=dict(color=BLUE, width=3, shape="spline")))
    fig.add_trace(go.Scatter(x=L(T.naive_pkt(ro.index)), y=L(ro["mae"]), name="Rolling MAE", line=dict(color=SKY, width=2, dash="dot")))
    if vr:
        fig.add_hline(y=vr, line_color="rgba(255,255,255,.4)", annotation_text="validation RMSE"); fig.add_hline(y=1.5 * vr, line_dash="dash", line_color=AMBER, annotation_text="drift level")
    fig.update_xaxes(tickformat="%-I %p<br>%a %-d")
    return fig_json(fig, 280)


UNIT = {"aw_target_aqi": "", "aw_target_temp": "°C", "aw_target_humidity": "%", "aw_target_uv": "", "aw_target_wind_speed": "km/h"}
SHOWN = ["aw_target_aqi", "aw_target_temp", "aw_target_humidity", "aw_target_uv", "aw_target_wind_speed", "aw_rain_probability"]
PRETTY = {"ridge": "Ridge", "random_forest": "Random forest", "sarimax": "SARIMAX", "lstm": "LSTM", "naive_24h": "Simple guess"}
LABEL = {"aw_target_aqi": "Air quality", "aw_target_temp": "Temperature", "aw_target_humidity": "Humidity", "aw_target_uv": "UV index", "aw_target_wind_speed": "Wind speed", "aw_rain_probability": "Chance of rain (Brier)"}
RESULT = {"yes": "Better", "no": "Worse", "tie": "About the same", "same": "Uses the simple guess", "collecting": "Collecting data", "untestable": "Too few rainy hours"}


def used_model(desc, rain_gain=None):
    name = desc.split(" (")[0].strip() if desc else ""
    if name == "naive_24h": return "Simple guess"
    if rain_gain is not None and rain_gain <= 0: return "Simple baseline"
    return PRETTY.get(name, name or "–")


def validation_rows(models):
    rows = []
    if models is None or models.empty:
        return rows
    for n in SHOWN:
        r = models[models["model"] == n]
        if r.empty: continue
        r = r.iloc[0]; rain = n == "aw_rain_probability"; kk = 3.6 if UNIT.get(n) == "km/h" else 1.0; desc = str(r.get("desc", "") or "")
        g = lambda key: (float(r[key]) if key in r.index and pd.notna(r[key]) else None)
        if rain:
            skill, b = g("brier_skill"), g("brier"); bn, bc = g("brier_naive"), g("brier_clim")
            base = min(x for x in (bn, bc) if x is not None) if (bn is not None or bc is not None) else None
            rows.append({"name": LABEL[n], "used": used_model(desc, skill), "model": f"{b:.4f}" if b is not None else "–", "guess": f"{base:.4f}" if base is not None else "–", "gain": f"{skill:.1f}%" if skill is not None else "–"})
            continue
        gain, rm_ = g("rmse_gain_vs_naive"), g("rmse"); nv = g("naive_rmse") or (rm_ / (1 - gain / 100) if rm_ and gain is not None and gain < 99 else None)
        rows.append({"name": LABEL[n] + (f" ({UNIT[n]})" if UNIT.get(n) else ""), "used": used_model(desc), "model": f"{rm_ * kk:.2f}" if rm_ is not None else "–",
                     "guess": f"{nv * kk:.2f}" if nv is not None else "–", "gain": "0.0%" if desc.startswith("naive_24h") else (f"{gain:.1f}%" if gain is not None else "–")})
    return rows


def live_check_rows(led, feats, models):
    acc = T.accuracy(led, feats, None, models)
    if acc.empty:
        return []
    f1 = lambda v: "–" if pd.isna(v) else f"{v:.1f}%"
    g = lambda v: "–" if pd.isna(v) else f"{v:g}"
    return [{"name": r["metric"], "checked": int(r["forecasts"]), "model": g(r["model_error"]), "guess": g(r["simple_guess_error"]), "live": f1(r["gain_pct"]), "valid": f1(r["valid_gain_pct"]),
             "result": RESULT[r["verdict"]] + (f" ({int(r['forecasts'])} of 24)" if r["verdict"] == "collecting" else ""), "verdict": r["verdict"]} for _, r in acc.iterrows()]


def calls_block(calls):
    out = {}
    now = pd.Timestamp.now(tz="UTC")
    for name, hrs in (("day", 24), ("week", 168), ("all", None)):
        w = calls if hrs is None or calls.empty else calls[calls["timestamp"] >= now - pd.Timedelta(hours=hrs)]
        s = T.call_stats(w); kind, txt = T.health(s)
        bad = w[w["status"] == "failed"].sort_values("timestamp", ascending=False).head(30) if len(w) else w
        out[name] = {"total": s["total"], "rate": f"{s['success_rate']} %" if s["total"] else "–", "failed": s["failed"], "speed": f"{s['median_ms'] / 1000:.1f} s" if s["median_ms"] else "–", "kind": kind, "text": txt,
                     "bad": [{"when": T.when(r["timestamp"]), "agent": r["agent"], "model": r["model"], "reason": T.classify_error(r["response"]), "details": str(r["response"])[:200]} for _, r in bad.iterrows()] if len(bad) else []}
    return out


# ------------------------------------------------------------------ EDA
def eda(snap, key):
    feats = snap["data"]["features"]
    if key not in SPEC or feats.empty or SPEC[key][3] not in feats.columns:
        return {"empty": True}
    _, label, unit, col, sc = SPEC[key]
    x = (feats[col] * sc).astype(float); xs = x.dropna()
    if xs.empty:
        return {"empty": True}
    u = f" {unit}" if unit else ""
    q1, q3 = xs.quantile(.25), xs.quantile(.75); iqr = q3 - q1
    outl = int(((xs < q1 - 1.5 * iqr) | (xs > q3 + 1.5 * iqr)).sum()) if iqr > 0 else int((xs > 0).sum() if key == "precip" else 0)
    kpis = [["Hourly readings", f"{len(x):,}"], ["Missing", f"{100 * x.isna().mean():.1f} %"], ["Mean", f"{xs.mean():.2f}{u}"], ["Std deviation", f"{xs.std():.2f}"], ["Maximum", f"{xs.max():.1f}{u}"]]
    stats = [["Count", f"{len(xs):,}"], ["Mean", f"{xs.mean():.2f}"], ["Std", f"{xs.std():.2f}"], ["Min", f"{xs.min():.2f}"], ["25%", f"{q1:.2f}"], ["Median", f"{xs.median():.2f}"], ["75%", f"{q3:.2f}"],
             ["95%", f"{xs.quantile(.95):.2f}"], ["Max", f"{xs.max():.2f}"], ["Skewness", f"{xs.skew():.2f}"], ["Outliers (1.5 x IQR)", f"{outl:,}"], ["Dates", f"{T.day(xs.index[0])} to {T.day(xs.index[-1])}"]]
    ax = f"{label} {unit}".strip()
    figs = {}
    ts = go.Figure(go.Scatter(x=L(T.naive_pkt(x.index)), y=L(x), mode="lines", line=dict(color=BLUE, width=1.5), name=label))
    ts.add_scatter(x=L(T.naive_pkt(x.index)), y=L(x.rolling(24, min_periods=6).mean()), mode="lines", line=dict(color=AMBER, width=2.5, shape="spline"), name="24-hour average")
    ts.update_yaxes(title=ax); ts.update_xaxes(tickformat="%a %-d %b"); figs["ts"] = fig_json(ts, 400)
    hg = go.Figure(go.Histogram(x=L(xs), nbinsx=40, marker_color=SKY)); hg.update_xaxes(title=ax); hg.update_yaxes(title="hours"); hg.update_layout(hovermode="closest"); figs["hist"] = fig_json(hg, 290)
    bx = go.Figure(go.Box(x=L(xs), marker_color=BLUE, boxmean=True, name="")); bx.update_xaxes(title=ax); bx.update_layout(hovermode="closest"); figs["box"] = fig_json(bx, 290)
    loc = x.copy(); loc.index = T.to_pkt(loc.index)
    by_h = loc.groupby(loc.index.hour).agg(["mean", "std"]).fillna(0)
    fh = go.Figure()
    fh.add_scatter(x=L(by_h.index), y=L(by_h["mean"] + by_h["std"]), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fh.add_scatter(x=L(by_h.index), y=L(by_h["mean"] - by_h["std"]), mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(90,169,255,0.18)", showlegend=False, hoverinfo="skip")
    fh.add_scatter(x=L(by_h.index), y=L(by_h["mean"]), mode="lines+markers", line=dict(color=BLUE, width=3, shape="spline"), name="Average")
    fh.update_xaxes(title="Hour of day (Karachi)", tickvals=list(range(0, 24, 2)), ticktext=[f"{h % 12 or 12} {'am' if h < 12 else 'pm'}" for h in range(0, 24, 2)]); figs["hourly"] = fig_json(fh, 290)
    by_d = loc.groupby(loc.index.dayofweek).mean().reindex(range(7))
    fd = go.Figure(go.Bar(x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], y=L(by_d), marker_color=SKY)); fd.update_yaxes(title=f"Average {unit}".strip()); fd.update_layout(hovermode="closest"); figs["weekday"] = fig_json(fd, 290)
    lags = list(range(1, 73)); xv = xs.reindex(feats.index).interpolate(limit=6).dropna()
    if len(xv) > 100:
        ac = [xv.autocorr(l) for l in lags]
        fa = go.Figure(go.Bar(x=lags, y=L(ac), marker_color=[AMBER if l % 24 == 0 else SKY for l in lags]))
        fa.update_xaxes(title="Hours earlier (amber = same hour 1, 2, 3 days before)", dtick=6); fa.update_yaxes(title="Autocorrelation", range=[-1, 1]); fa.update_layout(hovermode="closest")
        figs["acf"] = fig_json(fa, 270)
    cm = pd.DataFrame({m[1]: feats[m[3]] * m[4] for m in SIX if m[3] in feats.columns}).corr()
    hm = go.Figure(go.Heatmap(z=cm.round(3).values.tolist(), x=list(cm.columns), y=list(cm.columns), zmin=-1, zmax=1, colorscale=[[0, AMBER], [0.5, "#16223A"], [1, BLUE]],
                              text=cm.round(2).values.tolist(), texttemplate="%{text}", hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>"))
    hm.update_layout(hovermode="closest"); figs["heat"] = fig_json(hm, 400)
    return {"empty": False, "kpis": kpis, "stats": stats, "figs": figs}


# ------------------------------------------------------------------ explainability (SHAP and LIME files written by explain.py)
def explain_index():
    f = os.path.join(EXPLAIN_DIR, "index.json")
    if not os.path.exists(f):
        return []
    idx = json.load(open(f))
    return [{"key": k, "label": idx[k]["label"], "model": idx[k]["model"]} for k in ("aqi", "temperature", "humidity", "uv", "wind", "rain") if k in idx]


def explain(key):
    if key not in {e["key"] for e in explain_index()}:
        return None
    nice = lambda n: str(n).replace("_", " ")
    sh = pd.read_csv(os.path.join(EXPLAIN_DIR, f"shap_{key}.csv")).head(12).iloc[::-1]
    pts = pd.read_csv(os.path.join(EXPLAIN_DIR, f"shap_points_{key}.csv"))
    fb = go.Figure(go.Bar(x=L(sh["mean_abs_shap"]), y=[nice(v) for v in sh["feature"]], orientation="h", marker_color=BLUE, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fb.update_xaxes(title="Average impact on the forecast"); fb.update_layout(hovermode="closest")
    fs_ = go.Figure()
    for f in list(sh["feature"]):
        p = pts[pts["feature"] == f]
        fs_.add_scatter(x=L(p["shap"]), y=[nice(f)] * len(p), mode="markers", showlegend=False,
                        marker=dict(size=6, color=L(p["value_pct"]), colorscale=[[0, SKY], [1, AMBER]], cmin=0, cmax=1, opacity=0.75), hovertemplate="impact %{x:.3f}<extra></extra>")
    fs_.update_xaxes(title="SHAP value. Amber = high feature value, blue = low"); fs_.update_layout(hovermode="closest")
    out = {"shap_bar": fig_json(fb, 420), "shap_dir": fig_json(fs_, 420), "lime": None, "lime_title": ""}
    lf = os.path.join(EXPLAIN_DIR, f"lime_{key}.json")
    if os.path.exists(lf):
        lm = json.load(open(lf)); it = pd.DataFrame(lm["items"], columns=["rule", "weight"]).iloc[::-1]
        fl = go.Figure(go.Bar(x=L(it["weight"]), y=list(it["rule"]), orientation="h", marker_color=[AMBER if w < 0 else BLUE for w in it["weight"]], hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fl.update_xaxes(title="LIME weight. Blue raises the forecast, amber lowers it"); fl.update_layout(hovermode="closest")
        out["lime"] = fig_json(fl, 380); out["lime_title"] = f"One forecast explained: hour {lm['time'][:16]}, model output {lm['prediction']}"
    return out
