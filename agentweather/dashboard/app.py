import html
import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import transforms as T
from data import get_data, history_fill, live_now

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from alert_rules import ORDER, evaluate_path          # the same fixed hazard rules the Alert Agent uses

st.set_page_config(page_title="AgentWeather - Karachi", page_icon="🌤️", layout="wide")
BLUE, SKY, LAV, ROSE, INK = "#2E6FB7", "#A9CBEE", "#7FA6D6", "#E8913A", "#17324D"   # primary blue, light blue, mid blue, amber accent, navy text
PANEL, PANEL_LINE, GRID = "#EAF2FB", "#C5D9EE", "#D5E3F3"
EXPLAIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "explain")
st.markdown(f"""<style>
html {{font-size:17px}}
.hero {{background:linear-gradient(135deg,#D6E6F7 0%,#EAF2FB 100%);border:1px solid #C5D9EE;border-radius:22px;padding:22px 26px;display:flex;gap:22px;align-items:center;margin-bottom:10px}}
.hero-icon {{font-size:64px;line-height:1}}
.hero-sub {{color:#4A6F94;font-size:15px;margin-bottom:2px}}
.hero-title {{font-size:28px;font-weight:700;color:{INK};margin-bottom:6px}}
.hero-body {{font-size:18px;color:{INK}}}
.hero-foot {{font-size:14px;color:#5C7F9E;margin-top:8px}}
.card {{border-radius:16px;padding:12px 18px;margin:10px 0 6px;border:1px solid rgba(23,50,77,.12);color:{INK};font-size:18px;line-height:1.6}}
.pill {{display:inline-block;padding:2px 10px;border-radius:999px;font-size:14px;background:#D6E6F7;color:{INK};margin-left:6px}}
[data-testid="stMetric"] {{background:{PANEL};border:1px solid {PANEL_LINE};border-radius:16px;padding:10px 14px}}
[data-testid="stMetricValue"] {{font-size:1.8rem}}
[data-testid="stMetricLabel"] p {{font-size:15px}}
[data-testid="stCaptionContainer"] p {{font-size:14.5px}}
.block-container {{padding-top:1.2rem}}
.main-title {{text-align:center;font-size:2.6rem;font-weight:800;color:{INK};margin:0 0 .6rem;padding:0}}
.stTabs [data-baseweb="tab-list"] {{display:flex;width:100%;gap:0;background:transparent;padding:0;margin-bottom:10px}}
.stTabs [data-baseweb="tab"] {{flex:1 1 0;justify-content:center;height:68px;background:transparent;border:none;border-radius:10px 10px 0 0;transition:background .15s ease,color .15s ease;cursor:pointer}}
.stTabs [data-baseweb="tab"] p {{font-size:21px;font-weight:600;margin:0;color:{INK};display:flex;align-items:center;gap:10px}}
.stTabs [data-baseweb="tab"] span[data-testid="stIconMaterial"] {{font-size:30px}}
.stTabs [data-baseweb="tab"]:hover {{background:{PANEL}}}
.stTabs [data-baseweb="tab"]:hover p {{color:{BLUE}}}
.stTabs [aria-selected="true"] p {{color:{BLUE};font-weight:800}}
.stTabs [data-baseweb="tab-highlight"] {{background:{BLUE};height:5px;border-radius:5px 5px 0 0}}
.stTabs [data-baseweb="tab-border"] {{background:{PANEL_LINE};height:2px}}
h2, h3, h4, h5 {{font-family:Georgia,'Times New Roman',serif !important;color:{INK};font-weight:700}}
.stMarkdown p, .stMarkdown li, [data-testid="stRadio"] label p, [data-testid="stAlert"] p {{font-size:18px;line-height:1.65;color:{INK}}}
.hero-title {{font-family:Georgia,'Times New Roman',serif}}
.news {{background:{PANEL};border:1px solid {PANEL_LINE};border-left:8px solid {BLUE};border-radius:16px;padding:20px 26px;margin:6px 0 12px}}
.news-mast {{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:14px;letter-spacing:.12em;color:#3F6791;font-weight:700;text-transform:uppercase;border-bottom:2px solid {PANEL_LINE};padding-bottom:8px;margin-bottom:12px}}
.news-time {{color:{BLUE};font-size:16px;letter-spacing:.04em}}
.news-head {{font-family:Georgia,'Times New Roman',serif;font-size:32px;font-weight:700;line-height:1.25;color:{INK};margin-bottom:12px}}
.news-grid {{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:6px 0 14px}}
.news-box {{background:#F4F8FD;border:1px solid {PANEL_LINE};border-radius:12px;padding:12px 16px}}
.news-box h4 {{margin:0 0 8px;font-size:15px;letter-spacing:.1em;text-transform:uppercase;color:{BLUE}}}
.news-box div {{font-size:17px;line-height:1.7;color:{INK}}}
.news-body {{font-size:18px;line-height:1.7;color:{INK}}}
.news-foot {{font-size:13.5px;color:#5C7F9E;margin-top:10px}}
</style>""", unsafe_allow_html=True)

# key, label, unit, feature column, scale (stored unit -> shown unit)
SIX = [("aqi", "Air quality (AQI)", "", "aqi", 1.0), ("temperature_c", "Temperature", "°C", "temp_owm", 1.0),
       ("precip", "Precipitation", "mm/h", "precip_mm", 1.0), ("humidity_pct", "Humidity", "%", "humidity_owm", 1.0),
       ("uv_index", "UV index", "", "uv_index", 1.0), ("wind_speed_ms", "Wind speed", "km/h", "wind_speed", 3.6)]
SPEC = {m[0]: m for m in SIX}
HRS = {"Past 24 hours": 24, "Past 3 days": 72, "Past week": 168}
KMH = 3.6
LEDGER_KEY = {"precip": "precip_mm"}

def style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#F4F8FD",
                      font=dict(color=INK, size=14), legend=dict(orientation="h", y=1.12), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(gridcolor=GRID); fig.update_yaxes(gridcolor=GRID)
    return fig

def esc(x):
    return html.escape(str(x))

def hour_label(ts):
    ts = T.to_pkt(ts)
    return f"{ts.hour % 12 or 12}:00 {'am' if ts.hour < 12 else 'pm'}"

@st.fragment(run_every=30)
def clock():
    n = pd.Timestamp.now(tz=T.TZ)
    st.markdown(f"### {T.t12(n)}\n{T.day(n)}")

# ---------------------------------------------------------------- sidebar and data
with st.sidebar:
    st.markdown("## AgentWeather")
    st.caption("Karachi, times in Pakistan time")
    clock()
    refresh = st.button("Refresh data", width="stretch")

D, meta = get_data(force=refresh)
feats, led = D["features"], T.norm_ledger(D["ledger"])
alerts, reports, calls, drift, models = D["alerts"], D["reports"], D["calls"], D["drift"], D["models"]
now = pd.Timestamp.now(tz="UTC").floor("h")
live = live_now()
issued, fc, src = T.latest_forecast(led)
fill = history_fill()

with st.sidebar:
    st.caption(f"Data loaded at {T.t12(meta['at'])}")
    if not feats.empty:
        newest = feats.index[-1]
        st.caption(f"Newest stored reading: {T.when(newest)}")
        if now - newest.floor("h") > pd.Timedelta(hours=3):
            st.warning("Hourly data is more than 3 hours old.")

st.markdown('<h1 class="main-title">Karachi Weather</h1>', unsafe_allow_html=True)
tab_f, tab_a, tab_e, tab_x, tab_d, tab_m = st.tabs([":material/partly_cloudy_day: Forecast", ":material/smart_toy: Agent activity", ":material/bar_chart: EDA", ":material/psychology: Explainability", ":material/trending_up: Drift", ":material/model_training: Models"])

def grid24():
    """{key: (values in shown unit, estimated mask)} for the next 24 hours, all six metrics."""
    out = {}
    for key, label, unit, col, sc in SIX:
        v, miss = T.next24_grid(led, LEDGER_KEY.get(key, key), now)
        out[key] = (v * sc, miss)
    rp, rmiss = T.next24_grid(led, "rain_probability", now)
    out["rain_probability"] = (rp * 100 if rp.max() <= 1 else rp, rmiss)
    return out
G = grid24() if issued is not None else {}

# ================================================================ FORECAST
@st.fragment
def render_f():
    if issued is None:
        st.info("No forecasts yet. The first one appears after the next hourly run.")
    else:
        target = issued + pd.Timedelta(hours=24)
        icon = T.forecast_icon(fc, target)
        if not reports.empty:
            r = reports.iloc[-1]; head_, body, foot = r["headline"], r["body"], f"Report issued {T.when(r['timestamp'])}"
        else:
            head_, body, foot = "Forecast ready", "The first news-style report is written at 6 am Karachi time or when a new alert appears.", ""
        st.markdown(f"""<div class="hero"><div class="hero-icon">{icon}</div><div>
          <div class="hero-sub">Karachi weather report</div><div class="hero-title">{esc(head_)}</div>
          <div class="hero-body">{esc(body)}</div><div class="hero-foot">{esc(foot)}</div></div></div>""", unsafe_allow_html=True)

        # ---- next 24 h summary, all six metrics
        st.markdown("#### Next 24 hours")
        def rng(k):
            v = G[k][0].dropna()
            return (v.min(), v.max()) if len(v) else (np.nan, np.nan)
        c = st.columns(6)
        lo, hi = rng("temperature_c"); c[0].metric("Temperature", f"{lo:.0f} to {hi:.0f} °C")
        c[1].metric("Humidity", f"up to {rng('humidity_pct')[1]:.0f} %")
        _, w = rng("wind_speed_ms"); c[2].metric("Wind", f"up to {w:.0f} km/h")
        c[3].metric("UV index", f"up to {rng('uv_index')[1]:.1f}")
        a_ = rng("aqi")[1]; c[4].metric("Air quality", f"up to {a_:.0f}", help=T.aqi_cat(a_)[0] if a_ == a_ else None)
        c[5].metric("Rain chance", f"up to {rng('rain_probability')[1]:.0f} %", help=f"Peak rain amount {rng('precip')[1]:.1f} mm/h")

        # ---- right now
        if live:
            nv = {"temperature_c": live["temp"], "humidity_pct": live["humidity"], "uv_index": live["uv"], "wind_speed_ms": live["wind"], "aqi": live["aqi"]}
            note = f"Right now, measured {T.when(live['time'])}, source {live.get('source', '')}"
        elif not feats.empty:
            lr = feats.iloc[-1]; nv = {"temperature_c": lr.get("temp_owm"), "humidity_pct": lr.get("humidity_owm"), "uv_index": lr.get("uv_index"),
                                       "wind_speed_ms": lr.get("wind_speed"), "aqi": lr.get("aqi")}
            note = f"Latest stored reading, {T.when(feats.index[-1])}"
        else:
            nv, note = {}, ""
        if nv:
            st.caption(note)
            f_ = lambda v, d=0: "–" if v is None or pd.isna(v) else f"{v:.{d}f}"
            c = st.columns(5)
            c[0].metric("Temperature now", f"{f_(nv.get('temperature_c'), 1)} °C"); c[1].metric("Humidity now", f"{f_(nv.get('humidity_pct'))} %")
            c[2].metric("Wind now", f"{f_(None if nv.get('wind_speed_ms') is None else nv['wind_speed_ms'] * KMH)} km/h")
            c[3].metric("UV index now", f_(nv.get("uv_index"), 1)); c[4].metric("Air quality now", f_(nv.get("aqi")))

        # ---- chart with history and the next 24 h, every hour
        st.markdown("#### Hourly forecast chart")
        a, b = st.columns([4, 2])
        choice = a.radio("Metric", [m[0] for m in SIX], horizontal=True, key="fc_metric", format_func=lambda k: SPEC[k][1], label_visibility="collapsed")
        period = b.select_slider("History", list(HRS), value="Past 24 hours", key="fc_hist", label_visibility="collapsed")
        hours = HRS[period]
        key, label, unit, col, sc = SPEC[choice]
        grid = pd.date_range(now - pd.Timedelta(hours=hours - 1), now, freq="h", tz="UTC")
        meas = feats[col].reindex(grid) if not feats.empty else pd.Series(np.nan, index=grid)
        if len(fill) and col in fill.columns:
            meas = meas.fillna(fill[col].reindex(grid))
        meas = meas * sc
        lk = LEDGER_KEY.get(key, key)
        pr = led[led["metric"] == lk].drop_duplicates("target_time", keep="last").set_index("target_time")["value"] * sc
        fut, _ = G[key]
        fig = go.Figure()
        if key == "aqi":
            for lo_, hi_, nm, em, colr in T.AQI_BANDS[:5]:
                fig.add_hrect(y0=lo_, y1=hi_, fillcolor=colr, opacity=0.45, line_width=0, layer="below")
        fig.add_scatter(x=T.naive_pkt(grid), y=meas.values, name="Measured", mode="lines+markers", line=dict(color=BLUE, width=3), marker=dict(size=5),
                        hovertemplate="%{x|%-I:%M %p, %a %-d %b}<br>%{y:.1f}<extra>Measured</extra>")
        pp = pr.reindex(grid)
        fig.add_scatter(x=T.naive_pkt(grid), y=pp.values, name="Predicted 24 h earlier", mode="markers", marker=dict(color=LAV, size=7),
                        hovertemplate="%{x|%-I:%M %p, %a %-d %b}<br>%{y:.1f}<extra>Predicted</extra>")
        fig.add_scatter(x=T.naive_pkt(fut.index), y=fut.values, name="Forecast, next 24 hours", mode="lines+markers", line=dict(color=ROSE, width=3, dash="dot"),
                        marker=dict(size=7), hovertemplate="%{x|%-I:%M %p, %a %-d %b}<br>%{y:.1f}<extra>Forecast</extra>")
        if key == "precip":
            rp, _ = G["rain_probability"]
            fig.add_scatter(x=T.naive_pkt(rp.index), y=rp.values, name="Rain chance %", mode="lines", yaxis="y2", line=dict(color="#7FA6D6", width=2),
                            hovertemplate="%{x|%-I:%M %p}<br>%{y:.0f}%<extra>Rain chance</extra>")
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Rain chance %", range=[0, 100], showgrid=False))
        nx = T.naive_pkt(now)
        fig.add_shape(type="line", x0=nx, x1=nx, y0=0, y1=1, yref="paper", line=dict(color="#9DB7CF", dash="dash"))
        step = {24: 1, 72: 3, 168: 6}[hours]
        fig.update_xaxes(dtick=step * 3600000, tickformat="%-I %p" if hours == 24 else "%-I %p<br>%a %-d", tickangle=0 if hours == 24 else 0)
        fig.update_yaxes(title=f"{label} {unit}".strip()); fig.update_layout(hovermode="x unified")
        st.plotly_chart(style(fig, 400), width="stretch")

        # ---- tables, every hour
        st.markdown("#### Next 24 hours, hour by hour")
        names = {"aqi": "AQI", "temperature_c": "Temperature (°C)", "precip": "Rain amount (mm/h)", "rain_probability": "Rain chance (%)",
                 "humidity_pct": "Humidity (%)", "uv_index": "UV index", "wind_speed_ms": "Wind (km/h)"}
        tbl = pd.DataFrame({names[k]: G[k][0].round(1) for k in names})
        tbl.index = [f"{hour_label(t)}, {T.day(t)}" for t in tbl.index]; tbl.index.name = "Hour"
        st.dataframe(tbl, width="stretch", height=420)
        st.download_button("Download CSV", tbl.to_csv().encode(), "karachi_next_24h.csv", "text/csv")
        with st.expander(f"Every hour, {period.lower()}: {label}"):
            h = pd.DataFrame({"Measured": meas, "Predicted 24 h earlier": pp})
            h["Difference"] = h["Measured"] - h["Predicted 24 h earlier"]
            h = h.iloc[::-1].round(1); h.index = [f"{hour_label(t)}, {T.day(t)}" for t in h.index]; h.index.name = "Hour"
            st.dataframe(h, width="stretch", height=380)

# ================================================================ AGENT ACTIVITY
EMO = {"moderate": "⚠️", "high": "🚨", "severe": "🆘"}

@st.fragment
def render_alerts():
    # ---------------- alerts
    st.markdown("### 🚨 Alerts")
    if alerts.empty:
        st.success("✅ No alerts have been issued yet.")
    else:
        latest_ts = alerts["timestamp"].max()
        cur = alerts[alerts["timestamp"] == latest_ts].sort_values("level", key=lambda s_: s_.map(ORDER), ascending=False)
        st.warning(f"🚨 {len(cur)} active alert(s), issued {T.when(latest_ts)}")
        for _, a in cur.iterrows():
            bg = T.LEVELS.get(a["level"], ("", "#FFF6D6"))[1]
            name = next((m[1] for m in SIX if m[0] == a["metric"] or LEDGER_KEY.get(m[0]) == a["metric"]), "Rain chance" if a["metric"] == "rain_probability" else a["metric"])
            st.markdown(f"""<div class="card" style="background:{bg}"><b>{EMO.get(a['level'], '🚨')} {esc(name)}: {esc(a['level']).upper()}</b>
              <span class="pill">{esc(a['rule'])}</span></div>""", unsafe_allow_html=True)
            x = st.columns(3)
            x[0].info(f"👥 **General public**\n\n{a['general_public']}"); x[1].info(f"🩺 **Sensitive groups**\n\n{a['sensitive_groups']}"); x[2].info(f"👷 **Outdoor workers**\n\n{a['outdoor_workers']}")
        with st.expander(f"Alert history ({len(alerts)})"):
            hh = alerts.sort_values("timestamp", ascending=False).head(200)
            st.dataframe(pd.DataFrame({"Issued": T.when_series(hh["timestamp"]), "Metric": hh["metric"], "Level": hh["level"].map(lambda l: f"{EMO.get(l, '🚨')} {l}"), "Rule": hh["rule"],
                                       "General public": hh["general_public"]}), hide_index=True, width="stretch")


@st.fragment(run_every=30)
def render_news():
    st.markdown("### Weather report")
    n = pd.Timestamp.now(tz=T.TZ)
    lv = live_now()
    rr = reports.sort_values("timestamp", ascending=False).reset_index(drop=True) if not reports.empty else reports
    view = st.radio("View", ["Bulletin", "Earlier bulletins"], horizontal=True, key="rep_view", label_visibility="collapsed")
    if view == "Earlier bulletins":
        if len(rr) < 2:
            st.info("No earlier bulletins yet.")
        for i in range(1, min(len(rr), 9)):
            with st.expander(f"{T.when(rr.loc[i, 'timestamp'])}  |  {rr.loc[i, 'headline']}"):
                st.write(rr.loc[i, "body"])
        return
    now_html = "Current conditions are not available right now."
    if lv:
        aq = "–" if lv.get("aqi") is None else f"{lv['aqi']:.0f} ({T.aqi_cat(lv['aqi'])[0]})"
        now_html = (f"Temperature <b>{lv['temp']:.1f} °C</b><br>Humidity <b>{lv['humidity']:.0f} %</b><br>Wind <b>{lv['wind'] * KMH:.0f} km/h</b><br>"
                    f"UV index <b>{'–' if lv['uv'] is None else format(lv['uv'], '.1f')}</b><br>Air quality <b>{aq}</b><br><span style='font-size:13.5px;color:#5C7F9E'>Measured {esc(T.when(lv['time']))}, source {esc(lv.get('source', ''))}</span>")
    elif not feats.empty:
        lr = feats.iloc[-1]
        now_html = (f"Temperature <b>{lr['temp_owm']:.1f} °C</b><br>Humidity <b>{lr['humidity_owm']:.0f} %</b><br>Wind <b>{lr['wind_speed'] * KMH:.0f} km/h</b><br>"
                    f"UV index <b>{lr['uv_index']:.1f}</b><br>Air quality <b>{lr['aqi']:.0f}</b><br><span style='font-size:13.5px;color:#5C7F9E'>Latest stored reading {esc(T.when(feats.index[-1]))}</span>")
    nxt_html = "The 24-hour forecast is not available yet."
    if issued is not None:
        tt = G["temperature_c"][0]; hi_t, lo_t = tt.idxmax(), tt.idxmin()
        nxt_html = (f"High <b>{tt.max():.0f} °C</b> around {hour_label(hi_t)}, low <b>{tt.min():.0f} °C</b> around {hour_label(lo_t)}<br>"
                    f"Humidity up to <b>{G['humidity_pct'][0].max():.0f} %</b><br>Wind up to <b>{G['wind_speed_ms'][0].max():.0f} km/h</b><br>"
                    f"UV index up to <b>{G['uv_index'][0].max():.1f}</b><br>Air quality up to <b>{G['aqi'][0].max():.0f}</b><br>"
                    f"Chance of rain up to <b>{G['rain_probability'][0].max():.0f} %</b>")
    if len(rr):
        r = rr.iloc[0]; head_, body, foot = r["headline"], r["body"], f"Bulletin written {T.when(r['timestamp'])}"
    else:
        head_, body, foot = "Today's forecast for Karachi", "The written bulletin is produced at 6 am Karachi time and whenever a new alert appears.", ""
    st.markdown(f"""<div class="news"><div class="news-mast"><span>Karachi weather bulletin</span><span class="news-time">{esc(T.day(n))} &nbsp;|&nbsp; {esc(T.t12(n))} Pakistan time</span></div>
      <div class="news-head">{esc(head_)}</div>
      <div class="news-grid"><div class="news-box"><h4>Right now</h4><div>{now_html}</div></div><div class="news-box"><h4>Next 24 hours</h4><div>{nxt_html}</div></div></div>
      <div class="news-body">{esc(body)}</div><div class="news-foot">{esc(foot)}</div></div>""", unsafe_allow_html=True)

@st.fragment
def render_ops():
    # ---------------- hazard check, all six metrics
    st.markdown("### Hazard check, next 24 hours")
    st.caption("Fixed rules check all six metrics. Levels never come from the AI.")
    if issued is None:
        st.info("No forecasts yet.")
    else:
        path = []
        for ts in G["aqi"][0].index:
            f = {"aqi": G["aqi"][0][ts], "temperature_c": G["temperature_c"][0][ts], "humidity_pct": G["humidity_pct"][0][ts], "uv_index": G["uv_index"][0][ts],
                 "wind_speed_ms": G["wind_speed_ms"][0][ts] / KMH, "rain_probability": G["rain_probability"][0][ts] / 100, "precip_mm": G["precip"][0][ts]}
            path.append({"target_time": ts, "forecast": f})
        hit = {a["metric"]: a for a in evaluate_path(path)}
        rows = []
        for key, label, unit, col, sc in SIX:
            ms = ["rain_probability", "precip_mm"] if key == "precip" else [key]
            h_ = [hit[m] for m in ms if m in hit]
            top = max(h_, key=lambda a: ORDER[a["level"]]) if h_ else None
            peak = G[key][0]
            rows.append({"Metric": label, "Peak in next 24 h": f"{peak.max():.1f} {unit}".strip() if key != "temperature_c" else f"{peak.min():.0f} to {peak.max():.0f} °C",
                         "Status": (EMO[top["level"]] + " " + top["level"].upper()) if top else "✅ Safe", "Rule": top["rule"] if top else "No hazard threshold reached",
                         "Around": hour_label(top["target_time"]) if top else ""})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ---------------- agent calls
    st.markdown("### Agent calls")
    win = st.radio("Period", ["Last 24 hours", "Last 7 days", "All time"], horizontal=True, key="win")
    hrs_ = {"Last 24 hours": 24, "Last 7 days": 168, "All time": None}[win]
    w_calls = calls if hrs_ is None or calls.empty else calls[calls["timestamp"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hrs_)]
    s = T.call_stats(w_calls); kind, txt = T.health(s); getattr(st, kind)(txt)
    c = st.columns(4)
    c[0].metric("Calls", s["total"]); c[1].metric("Worked", f"{s['success_rate']} %" if s["total"] else "–")
    c[2].metric("Failed", s["failed"]); c[3].metric("Typical speed", f"{s['median_ms'] / 1000:.1f} s" if s["median_ms"] else "–")
    bad = w_calls[w_calls["status"] == "failed"].sort_values("timestamp", ascending=False) if len(w_calls) else w_calls
    st.markdown("#### Failed agent calls")
    if len(bad) == 0:
        st.success("No failed calls in this period.")
    else:
        st.dataframe(pd.DataFrame({"When": T.when_series(bad["timestamp"]), "Agent": bad["agent"], "Model": bad["model"],
                                   "Reason": bad["response"].map(T.classify_error), "Details": bad["response"].str.slice(0, 200)}), hide_index=True, width="stretch")


# ================================================================ EDA
@st.fragment
def render_e():
    st.markdown("### Exploratory data analysis")
    e_key = st.radio("Metric", [m[0] for m in SIX], horizontal=True, format_func=lambda k: SPEC[k][1], key="eda_metric", label_visibility="collapsed")
    _, e_label, e_unit, e_col, e_sc = SPEC[e_key]
    if feats.empty or e_col not in feats.columns:
        st.info("No stored data yet.")
    else:
        x = (feats[e_col] * e_sc).astype(float); xs = x.dropna()
        u = f" {e_unit}" if e_unit else ""
        c = st.columns(5)
        c[0].metric("Hourly readings", f"{len(x):,}"); c[1].metric("Missing", f"{100 * x.isna().mean():.1f} %")
        c[2].metric("Mean", f"{xs.mean():.2f}{u}"); c[3].metric("Std deviation", f"{xs.std():.2f}"); c[4].metric("Maximum", f"{xs.max():.1f}{u}")
        q1, q3 = xs.quantile(.25), xs.quantile(.75); iqr = q3 - q1
        outl = int(((xs < q1 - 1.5 * iqr) | (xs > q3 + 1.5 * iqr)).sum()) if iqr > 0 else int((xs > 0).sum() if e_key == "precip" else 0)
        stats = pd.DataFrame({"Statistic": ["Count", "Mean", "Std", "Min", "25%", "Median", "75%", "95%", "Max", "Skewness", "Outliers (1.5 x IQR)", "Range of dates"],
                              "Value": [f"{len(xs):,}", f"{xs.mean():.2f}", f"{xs.std():.2f}", f"{xs.min():.2f}", f"{q1:.2f}", f"{xs.median():.2f}", f"{q3:.2f}",
                                        f"{xs.quantile(.95):.2f}", f"{xs.max():.2f}", f"{xs.skew():.2f}", f"{outl:,}",
                                        f"{T.day(xs.index[0])} to {T.day(xs.index[-1])}"]})
        g1, g2 = st.columns([1, 2])
        g1.dataframe(stats, hide_index=True, width="stretch", height=455)
        ts = go.Figure(go.Scatter(x=T.naive_pkt(x.index), y=x.values, mode="lines", line=dict(color=BLUE, width=1.5), name=e_label))
        ts.add_scatter(x=T.naive_pkt(x.index), y=x.rolling(24, min_periods=6).mean().values, mode="lines", line=dict(color=ROSE, width=2.5), name="24-hour average")
        ts.update_yaxes(title=f"{e_label} {e_unit}".strip()); ts.update_xaxes(tickformat="%a %-d %b")
        g2.plotly_chart(style(ts, 450), width="stretch")
        st.markdown("#### Distribution")
        d1, d2 = st.columns(2)
        hg = go.Figure(go.Histogram(x=xs, nbinsx=40, marker_color=SKY)); hg.update_xaxes(title=f"{e_label} {e_unit}".strip()); hg.update_yaxes(title="hours")
        d1.plotly_chart(style(hg, 300), width="stretch")
        bx = go.Figure(go.Box(x=xs, marker_color=BLUE, boxmean=True, name="")); bx.update_xaxes(title=f"{e_label} {e_unit}".strip())
        d2.plotly_chart(style(bx, 300), width="stretch")
        st.markdown("#### Daily pattern and weekly pattern")
        p1, p2 = st.columns(2)
        loc = x.copy(); loc.index = T.to_pkt(loc.index)
        by_h = loc.groupby(loc.index.hour).agg(["mean", "std"]).fillna(0)
        fh = go.Figure()
        fh.add_scatter(x=by_h.index, y=by_h["mean"] + by_h["std"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fh.add_scatter(x=by_h.index, y=by_h["mean"] - by_h["std"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(46,111,183,0.22)", showlegend=False, hoverinfo="skip")
        fh.add_scatter(x=by_h.index, y=by_h["mean"], mode="lines+markers", line=dict(color=BLUE, width=3), name="Average")
        fh.update_xaxes(title="Hour of day (Karachi)", dtick=2, tickvals=list(range(0, 24, 2)), ticktext=[f"{h % 12 or 12} {'am' if h < 12 else 'pm'}" for h in range(0, 24, 2)])
        p1.plotly_chart(style(fh, 300), width="stretch")
        by_d = loc.groupby(loc.index.dayofweek).mean().reindex(range(7))
        fd = go.Figure(go.Bar(x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], y=by_d.values, marker_color=LAV)); fd.update_yaxes(title=f"Average {e_unit}".strip())
        p2.plotly_chart(style(fd, 300), width="stretch")
        st.markdown("#### Memory: how much does today look like earlier hours?")
        lags = list(range(1, 73)); xv = xs.reindex(feats.index).interpolate(limit=6).dropna()
        ac = [xv.autocorr(l) for l in lags] if len(xv) > 100 else []
        if ac:
            fa = go.Figure(go.Bar(x=lags, y=ac, marker_color=[ROSE if l % 24 == 0 else SKY for l in lags]))
            fa.update_xaxes(title="Hours earlier (pink = same hour 1, 2, 3 days before)", dtick=6); fa.update_yaxes(title="Autocorrelation", range=[-1, 1])
            st.plotly_chart(style(fa, 280), width="stretch")
        st.markdown("#### How the six metrics relate")
        cm = pd.DataFrame({m[1]: feats[m[3]] * m[4] for m in SIX if m[3] in feats.columns}).corr()
        hm = go.Figure(go.Heatmap(z=cm.values, x=cm.columns, y=cm.columns, zmin=-1, zmax=1, colorscale=[[0, ROSE], [0.5, "#F4F8FD"], [1, BLUE]],
                                  text=cm.round(2).values, texttemplate="%{text}", hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>"))
        st.plotly_chart(style(hm, 420), width="stretch")

# ================================================================ EXPLAINABILITY
@st.fragment
def render_x():
    st.markdown("### Why does the model forecast what it forecasts?")
    idx_file = os.path.join(EXPLAIN_DIR, "index.json")
    if not os.path.exists(idx_file):
        st.info("No explanations found. Run explain.py once (see the setup steps) and commit the files in dashboard/explain.")
    else:
        index = json.load(open(idx_file))
        xk = st.radio("Metric", [k for k in ("aqi", "temperature", "humidity", "uv", "wind", "rain") if k in index], horizontal=True, key="xai",
                      format_func=lambda k: index[k]["label"], label_visibility="collapsed")
        st.caption(f"Model explained: {index[xk]['model']}. Features are the hourly weather readings and their lags and averages.")
        nice = lambda n: n.replace("_", " ")
        sh = pd.read_csv(os.path.join(EXPLAIN_DIR, f"shap_{xk}.csv")).head(12).iloc[::-1]
        pts = pd.read_csv(os.path.join(EXPLAIN_DIR, f"shap_points_{xk}.csv"))
        c1, c2 = st.columns(2)
        fb = go.Figure(go.Bar(x=sh["mean_abs_shap"], y=sh["feature"].map(nice), orientation="h", marker_color=BLUE, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fb.update_xaxes(title="SHAP: average impact on the forecast")
        c1.markdown("**SHAP: most important features**"); c1.plotly_chart(style(fb, 420), width="stretch")
        order = list(sh["feature"])
        fs_ = go.Figure()
        for f in order:
            p = pts[pts["feature"] == f]
            fs_.add_scatter(x=p["shap"], y=[nice(f)] * len(p), mode="markers", showlegend=False,
                            marker=dict(size=6, color=p["value_pct"], colorscale=[[0, SKY], [1, ROSE]], cmin=0, cmax=1, opacity=0.75),
                            hovertemplate="impact %{x:.3f}<extra></extra>")
        fs_.update_xaxes(title="SHAP value (pushes the forecast down or up). Pink = high feature value, blue = low")
        c2.markdown("**SHAP: direction of impact**"); c2.plotly_chart(style(fs_, 420), width="stretch")
        lf = os.path.join(EXPLAIN_DIR, f"lime_{xk}.json")
        if os.path.exists(lf):
            lm = json.load(open(lf)); it = pd.DataFrame(lm["items"], columns=["rule", "weight"]).iloc[::-1]
            fl = go.Figure(go.Bar(x=it["weight"], y=it["rule"], orientation="h", marker_color=[ROSE if w < 0 else BLUE for w in it["weight"]],
                                  hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            fl.update_xaxes(title="LIME weight (blue raises the forecast, pink lowers it)")
            st.markdown(f"**LIME: one forecast explained** (hour {lm['time'][:16]}, model output {lm['prediction']})")
            st.plotly_chart(style(fl, 380), width="stretch")

# ================================================================ DRIFT
@st.fragment
def render_d():
    st.markdown("### Drift")
    if drift.empty:
        st.info("No drift checks yet. They run every hour.")
    else:
        last = drift.iloc[-1]
        c = st.columns(4)
        c[0].metric("Data drift (live vs training features)", "Yes" if last["data_drift"] else "No")
        c[1].metric("Features drifted", f"{int(last['n_drifted'])} of 11")
        c[2].metric("Model drift (recent vs validation error)", "Yes" if last["model_drift"] else "No")
        c[3].metric("Last check", T.t12(last["timestamp"]), help=T.day(last["timestamp"]))
        st.caption(f"Action: {last['action']}")
        try:
            det = json.loads(last["details"])
        except Exception:
            det = {}
        psi = T.drift_psi(last["details"])
        if not psi.empty:
            st.markdown("#### Data drift: PSI per feature (last 7 days vs training data)")
            colors = ["#C8553D" if v >= 0.25 else ("#F2C879" if v >= 0.1 else SKY) for v in psi["psi"]]
            fig = go.Figure(go.Bar(x=psi["feature"], y=psi["psi"], marker_color=colors, hovertemplate="%{x}<br>PSI %{y:.2f}<extra></extra>"))
            fig.add_hline(y=0.25, line_dash="dash", line_color="#9DB7CF", annotation_text="drift threshold 0.25")
            fig.update_yaxes(type="log", title="PSI (log scale)"); fig.update_xaxes(tickformat=None)
            st.plotly_chart(style(fig, 300), width="stretch")
            psi["status"] = psi["psi"].map(T.psi_level)
            pick = st.selectbox("Compare a feature", psi["key"], key="drift_pick", format_func=lambda k: f"{T.FRIENDLY.get(k, k)} ({psi.set_index('key').loc[k, 'status']})")
            if pick in feats.columns and len(feats) > 200:
                ref, cur_ = feats[pick].iloc[:-168].dropna(), feats[pick].iloc[-168:].dropna()
                kx = KMH if pick == "wind_speed" else 1.0
                h = go.Figure()
                h.add_histogram(x=ref * kx, name="Training data", histnorm="probability density", marker_color=SKY, opacity=0.7)
                h.add_histogram(x=cur_ * kx, name="Live, last 7 days", histnorm="probability density", marker_color=ROSE, opacity=0.7)
                h.update_layout(barmode="overlay"); h.update_xaxes(title=T.FRIENDLY.get(pick, pick) + (" (km/h)" if kx != 1 else ""))
                st.plotly_chart(style(h, 300), width="stretch")
        st.markdown("#### Model drift: recent forecast error vs validation error")
        md = det.get("model", {})
        mrows = []
        for m, v in md.items():
            lab = next((s_[1] for s_ in SIX if s_[0] == m), m); k_ = SPEC.get(m, (0, 0, 0, 0, 1.0))[4]
            if v.get("status") == "skipped":
                mrows.append({"Metric": lab, "Recent error": "–", "Validation error": "–", "Ratio": "–", "Forecasts checked": v.get("points", 0), "Drift": "Not enough data yet"})
            else:
                mrows.append({"Metric": lab, "Recent error": round(v["recent_rmse"] * k_, 2), "Validation error": round(v["valid_rmse"] * k_, 2), "Ratio": v["ratio"],
                              "Forecasts checked": v["points"], "Drift": "Yes" if v["drifted"] else "No"})
        if mrows:
            st.dataframe(pd.DataFrame(mrows).astype(str), hide_index=True, width="stretch")
            st.caption("Model drift is flagged when the recent error is more than 1.5 times the validation error.")
        else:
            st.info("Model drift is checked once enough forecasts have been verified against real readings.")

        st.markdown("#### Drift over time")
        dd = drift.copy(); dd["t"] = pd.to_datetime(dd["timestamp"], utc=True).dt.floor("h")
        dd["max_psi"] = pd.to_numeric(dd["max_psi"], errors="coerce"); dd["n_drifted"] = pd.to_numeric(dd["n_drifted"], errors="coerce")
        dd = dd.sort_values("timestamp").groupby("t", as_index=False).last()
        g1, g2 = st.columns([3, 2])
        what_ = g1.radio("Show", ["Largest PSI", "Features drifted"], horizontal=True, key="dwhat")
        use_log = g2.toggle("Log scale", value=False, key="dlog")
        ycol = "max_psi" if what_ == "Largest PSI" else "n_drifted"; d3 = dd.dropna(subset=[ycol])
        if not d3.empty:
            fig = go.Figure(go.Scatter(x=T.naive_pkt(d3["t"]), y=d3[ycol], mode="lines+markers", line=dict(color=BLUE, width=3), marker=dict(size=8),
                                       hovertemplate="%{x|%-I:%M %p, %a %-d %b}<br>%{y:.2f}<extra></extra>"))
            fig.add_hline(y=0.25 if ycol == "max_psi" else 3, line_dash="dash", line_color="#9DB7CF")
            fig.update_yaxes(title=what_, type="log" if use_log and (d3[ycol] > 0).all() else "linear")
            fig.update_xaxes(tickformat="%-I %p<br>%a %-d %b"); fig.update_layout(showlegend=False)
            st.plotly_chart(style(fig, 280), width="stretch")
        st.markdown("#### Drift events")
        ev = drift[(drift["triggered"] == True) | (drift["data_drift"] == True) | (drift["model_drift"] == True)].sort_values("timestamp", ascending=False).head(100)
        if ev.empty:
            st.write("No drift events yet.")
        else:
            st.dataframe(pd.DataFrame({"When": T.when_series(ev["timestamp"]), "Data drift": ev["data_drift"].map({True: "Yes", False: "No"}),
                                       "Model drift": ev["model_drift"].map({True: "Yes", False: "No"}), "Features": ev["n_drifted"], "Largest PSI": ev["max_psi"].round(2),
                                       "Retraining": ev["triggered"].map({True: "Triggered", False: "No"}), "Action": ev["action"]}), hide_index=True, width="stretch")

# ================================================================ MODELS
IN_USE = {"aw_target_aqi": "aqi", "aw_target_temp": "temperature_c", "aw_target_humidity": "humidity_pct", "aw_target_uv": "uv_index",
          "aw_target_wind_speed": "wind_speed_ms", "aw_rain_probability": "rain_probability"}
@st.fragment
def render_m():
    st.markdown("### Models against the simple guess")
    st.caption("The simple guess says tomorrow will be the same as now. Rain is judged by the Brier score on the chance of rain.")
    period = st.radio("Checked over", ["Last 3 days", "Last 7 days", "All checked forecasts"], horizontal=True, index=2, key="accwin")
    acc = T.accuracy(led, feats, {"Last 3 days": 72, "Last 7 days": 168, "All checked forecasts": None}[period])
    if acc.empty:
        st.info("Not enough verified forecasts yet.")
    else:
        verdicts = {"yes": "Yes", "no": "No", "same": "Uses the simple guess (no model beat it in testing)", "untestable": "No rain happened, cannot judge"}
        acc["Beats the simple guess?"] = acc["verdict"].map(verdicts)
        colors = {"yes": SKY, "no": ROSE, "same": LAV, "untestable": "#C9D6E6"}
        fig = go.Figure(go.Bar(x=acc["metric"], y=acc["gain_pct"].fillna(0), marker_color=[colors[v] for v in acc["verdict"]]))
        fig.add_hline(y=0, line_color="#9DB7CF"); fig.update_yaxes(title="% better than the simple guess"); fig.update_xaxes(tickformat=None)
        st.plotly_chart(style(fig, 300), width="stretch")
        st.dataframe(acc[["metric", "forecasts", "measure", "model_error", "simple_guess_error", "gain_pct", "Beats the simple guess?"]].rename(columns={
            "metric": "Measurement", "forecasts": "Forecasts checked", "measure": "Error measure", "model_error": "Model error",
            "simple_guess_error": "Simple-guess error", "gain_pct": "Improvement %"}), hide_index=True, width="stretch")
    st.markdown("### Registered models")
    if models.empty:
        st.info("No models found in the registry.")
    else:
        m = models.copy(); m["Measurement"] = m["model"].map(lambda n: T.MODEL_LABELS.get(n, n))
        def in_use(n):
            if n in ("aw_target_wind_u", "aw_target_wind_v"): return "Yes (wind direction)"
            s_ = str(src.get(IN_USE.get(n), "")) if issued is not None else ""
            return "–" if not s_ else ("No, simple guess used" if s_.startswith("naive") else "Yes")
        m["In use"] = m["model"].map(in_use)
        cols = ["Measurement", "version"] + [c_ for c_ in ("rmse", "rmse_gain_vs_naive", "brier") if c_ in m.columns] + ["In use"]
        st.dataframe(m[cols].rename(columns={"version": "Version", "rmse": "Validation error (RMSE)", "rmse_gain_vs_naive": "Better than simple guess %", "brier": "Rain score (lower is better)"}),
                     hide_index=True, width="stretch")

# ================================================================ RENDER
with tab_f: render_f()
with tab_a:
    render_alerts()
    render_news()
    render_ops()
with tab_e: render_e()
with tab_x: render_x()
with tab_d: render_d()
with tab_m: render_m()