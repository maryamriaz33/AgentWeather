/* AgentWeather dashboard. One page, six box tabs. The server keeps data in memory, so every call here is quick. */
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const dash = v => (v === null || v === undefined ? "–" : v);
const ICON = {
  forecast: '<svg viewBox="0 0 24 24"><path d="M7 18a4 4 0 0 1-.6-7.96A5.5 5.5 0 0 1 17 8.5a4.5 4.5 0 0 1 .5 9H7z"/></svg>',
  alerts: '<svg viewBox="0 0 24 24"><path d="M12 3 2.5 20h19L12 3z"/><path d="M12 10v5M12 17.5v.01"/></svg>',
  reports: '<svg viewBox="0 0 24 24"><rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 8h8M8 12h8M8 16h5"/></svg>',
  drift: '<svg viewBox="0 0 24 24"><path d="M3 17l5-6 4 4 8-10"/><path d="M14 5h6v6"/></svg>',
  eda: '<svg viewBox="0 0 24 24"><path d="M4 20V10M10 20V4M16 20v-8M22 20H2"/></svg>',
  explain: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1"/></svg>'
};
const TABS = [["forecast", "Forecast", "Next 24 hours"], ["alerts", "Alerts", "Safety checks"], ["reports", "Weather Reports", "Daily bulletin"],
  ["drift", "Drift Monitoring", "Data and model"], ["eda", "EDA", "Explore the data"], ["explain", "Explainability", "SHAP and LIME"]];
const FM = [["temperature_c", "Temperature"], ["aqi", "Air quality"], ["precip", "Precipitation"], ["humidity_pct", "Humidity"], ["uv_index", "UV index"], ["wind_speed_ms", "Wind"]];
const EM = [["aqi", "Air quality"], ["temperature_c", "Temperature"], ["precip", "Precipitation"], ["humidity_pct", "Humidity"], ["uv_index", "UV index"], ["wind_speed_ms", "Wind"]];

let S = null, lastRaw = "", tab = localStorage.getItem("aw_tab") || "forecast";
const ui = { fm: "temperature_c", eda: "aqi", xai: null, cmp: null, roll: null, calls: "day", alertRes: null };
let xaiIndex = null;

/* ---------- plotting ---------- */
function plot(id, fig) {
  const el = document.getElementById(id);
  if (!el || !fig || !window.Plotly) return;
  Plotly.react(el, fig.data, { ...fig.layout, autosize: true }, { displayModeBar: false, responsive: true });
}
async function api(url, opt) { const r = await fetch(url, opt); if (!r.ok) throw new Error(r.status); return r.json(); }

/* ---------- clock (no server calls) ---------- */
function tickClock() {
  const n = new Date();
  $("#clock-time").textContent = n.toLocaleTimeString("en-US", { timeZone: "Asia/Karachi", hour: "numeric", minute: "2-digit", second: "2-digit" });
  $("#clock-date").textContent = n.toLocaleDateString("en-GB", { timeZone: "Asia/Karachi", weekday: "long", day: "numeric", month: "long", year: "numeric" });
}
setInterval(tickClock, 1000); tickClock();

/* ---------- sidebar and boxes ---------- */
function renderSide() {
  const s = S.side, pos = s.uv == null ? 0 : Math.min(100, (s.uv / 12) * 100);
  $("#side-body").innerHTML = `
    <div class="now"><div class="icon">${s.icon}</div><div class="temp">${s.temp == null ? "–" : Math.round(s.temp)}<sup>°C</sup></div>
      <div class="cond">${esc(s.condition)}</div>${s.feels != null ? `<div class="feels">Feels like ${Math.round(s.feels)}°C</div>` : ""}</div>
    <div class="kv"><div><b>${dash(s.cloud)}%</b><span>Cloud cover</span></div><div><b>${dash(s.humidity)}%</b><span>Humidity</span></div>
      <div><b>${dash(s.wind)} km/h</b><span>Wind</span></div><div><b>${dash(s.aqi)}</b><span>${esc(s.aqi_cat || "Air quality")}</span></div></div>
    <div class="uv"><div class="row"><span class="mut">UV index</span><b>${dash(s.uv)}</b></div>
      <div class="bar"><i style="left:calc(${pos}% - 2px)"></i></div>
      <div class="leg"><span>Low</span><span>Moderate</span><span>High</span><span>Very high</span><span>Extreme</span></div>
      ${s.uv_cat ? `<div class="mut" style="margin-top:6px">${esc(s.uv_cat)}</div>` : ""}</div>
    <div class="src">${esc(s.source)}${s.measured ? `, ${esc(s.measured)}` : ""}</div>`;
}
function renderTop() {
  const t = S.loaded_at ? new Date(S.loaded_at).toLocaleTimeString("en-US", { timeZone: "Asia/Karachi", hour: "numeric", minute: "2-digit" }) : "";
  $("#sync-text").textContent = S.error ? "Hopsworks unreachable, showing last data" : `Data updated ${t}`;
  $(".dot").classList.toggle("bad", !!S.error);
  const b = $("#stale"); b.hidden = !S.stale;
  if (S.stale) b.textContent = `Hourly data is more than 3 hours old. Newest stored reading: ${S.newest}.`;
}
function renderBoxes() {
  const tag = k => k === "alerts" && S.badges.alerts ? `<span class="tag">${S.badges.alerts}</span>` : (k === "drift" && S.badges.drift ? `<span class="tag red">${esc(S.badges.drift)}</span>` : "");
  $("#boxes").innerHTML = TABS.map(([k, n, sub]) => `<button class="box ${k === tab ? "on" : ""}" data-tab="${k}">${ICON[k]}<b>${n}</b><small>${sub}</small>${tag(k)}</button>`).join("");
  $$(".box").forEach(b => b.onclick = () => { tab = b.dataset.tab; ui.alertRes = null; localStorage.setItem("aw_tab", tab); renderBoxes(); renderPanel(true); });
}

/* ---------- helpers for pieces ---------- */
const chips = (list, cur, attr) => `<div class="chips">${list.map(([k, n]) => `<button class="chip ${k === cur ? "on" : ""}" data-${attr}="${k}">${n}</button>`).join("")}</div>`;
const table = (head, rows, cls = []) => `<div class="tw"><table><thead><tr>${head.map((h, i) => `<th class="${cls[i] || ""}">${h}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>`;
const level = l => `<span class="lv ${l}">${l}</span>`;

/* ---------- FORECAST ---------- */
function tForecast() {
  const f = S.forecast;
  if (!f) return `<div class="card empty">No forecast yet. The first one appears after the next hourly run.</div>`;
  const cards = f.cards.map(c => `<div class="m"><div class="l">${c.label}</div><div class="v">${dash(c.value)}<small>${esc(c.unit)}</small></div><div class="s">${esc(c.sub)}</div><div class="n">${esc(c.next)}</div></div>`).join("");
  const strip = f.strip.map(h => `<div class="hr"><div class="t">${h.t}</div><div class="i">${h.icon}</div><div class="d">${dash(h.temp)}°</div><div class="w">${dash(h.wind)} km/h</div></div>`).join("");
  const rows = f.table.map(r => `<tr class="${r.kind === "Measured" ? "m-row" : ""} ${r.now ? "now-row" : ""}"><td>${esc(r.hour)}</td><td class="tx">${r.now ? "Now" : r.kind}</td><td>${dash(r.aqi)}</td><td>${dash(r.temp)}</td><td>${dash(r.rain_mm)}</td><td>${dash(r.rain_pct)}</td><td>${dash(r.hum)}</td><td>${dash(r.uv)}</td><td>${dash(r.wind)}</td></tr>`).join("");
  return `<div class="grid6">${cards}</div>
    <div class="card"><h3>Next 24 hours</h3><div class="strip">${strip}</div></div>
    <div class="card"><h3>Hourly forecast chart</h3>${chips(FM, ui.fm, "fm")}<div id="fchart" class="plot" style="height:380px"></div></div>
    <div class="card"><h3>Hourly table, past 24 hours and next 24 hours<button class="btn" id="csv">Download CSV</button></h3>
      <div id="ftable">${table(["Hour", "Type", "AQI", "Temp (°C)", "Rain (mm/h)", "Rain chance (%)", "Humidity (%)", "UV", "Wind (km/h)"], rows, ["", "tx"])}</div></div>`;
}
async function aForecast() {
  $$("[data-fm]").forEach(b => b.onclick = () => { ui.fm = b.dataset.fm; $$("[data-fm]").forEach(x => x.classList.toggle("on", x === b)); drawFChart(); });
  drawFChart();
  const now = $(".now-row"), tw = $("#ftable .tw");
  if (now && tw) tw.scrollTop = Math.max(0, now.offsetTop - 120);
  $("#csv").onclick = () => {
    const rows = S.forecast.table.map(r => [r.hour, r.now ? "Now" : r.kind, r.aqi, r.temp, r.rain_mm, r.rain_pct, r.hum, r.uv, r.wind].map(v => `"${v ?? ""}"`).join(","));
    const csv = ["Hour,Type,AQI,Temp C,Rain mm/h,Rain chance %,Humidity %,UV,Wind km/h", ...rows].join("\n");
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = "karachi_hourly_forecast.csv"; a.click();
  };
}
async function drawFChart() { try { const r = await api(`/api/forecast_chart?metric=${ui.fm}`); plot("fchart", r.fig); } catch (e) { } }

/* ---------- ALERTS ---------- */
function alertCards(list) {
  return list.map(a => `<div class="acard ${a.level}"><div class="hd">${level(a.level)}<b>${esc(a.name)}</b></div>
    <div class="sub">Peak ${esc(a.value)}${a.at ? ` around ${esc(a.at)}` : ""}. ${esc(a.rule)}</div>
    <div class="adv"><div><h5>General public</h5>${esc(a.general_public)}</div><div><h5>Sensitive groups</h5>${esc(a.sensitive_groups)}</div><div><h5>Outdoor workers</h5>${esc(a.outdoor_workers)}</div></div></div>`).join("");
}
function tAlerts() {
  const n = S.alerts.length, res = ui.alertRes;
  const list = S.alerts.length ? S.alerts : (res && res.alerts ? res.alerts : []);
  const tiles = S.hazards.map(h => `<div class="tile"><b>${esc(h.label)}</b><div class="p">${esc(h.peak)}</div>${level(h.level)}<div class="at">${h.at ? `Around ${esc(h.at)}` : "Within safe limits"}</div></div>`).join("");
  const jr = S.journal.map(j => `<tr><td>${esc(j.when)}</td><td class="tx">${esc(j.name)}</td><td class="tx">${level(j.level)}</td><td class="tx">${esc(j.rule)}</td><td class="tx">${esc(j.public)}</td></tr>`).join("");
  return `<div class="card"><div class="abar"><div><h2>${n ? `${n} active alert${n > 1 ? "s" : ""}` : "All clear"}</h2>
      <p>Fixed rules check all six metrics for every hour of the next 24 hours.</p></div>
      <button class="btn primary ${n ? "warn" : ""}" id="chk">Check alerts now</button></div>
      <div class="mut" id="chk-msg" style="margin-top:10px">${res ? esc(res.message || "") + (res.checked_at ? ` Checked ${esc(res.checked_at)}.` : "") : ""}</div></div>
    <div id="acards">${n || (res && res.alerts && res.alerts.length) ? alertCards(list) : ""}</div>
    <div class="card"><h3>Hazard check, next 24 hours</h3><div class="tiles">${tiles || '<div class="empty">No forecast yet.</div>'}</div></div>
    <details><summary>Alert journal (${S.journal.length})</summary>${S.journal.length ? table(["Issued", "Metric", "Level", "Rule", "Public advice"], jr, ["", "tx", "tx", "tx", "tx"]) : '<div class="empty">No alerts saved yet.</div>'}</details>`;
}
function aAlerts() {
  const b = $("#chk");
  b.onclick = async () => {
    b.disabled = true; b.textContent = "Checking";
    try {
      const r = await api("/api/alerts/check", { method: "POST" });
      ui.alertRes = r; renderPanel(false);
      setTimeout(fetchState, 2500);
    } catch (e) { b.disabled = false; b.textContent = "Check alerts now"; $("#chk-msg").textContent = "The check could not run. Try again in a moment."; }
  };
}

/* ---------- WEATHER REPORTS ---------- */
function tReports() {
  const r = S.report, a = r.alert;
  const al = a ? `<div class="alertline">${level(a.level)}<b>${esc(a.name)}</b><span>Peak ${esc(a.value)}${a.at ? ` around ${esc(a.at)}` : ""}. ${esc(a.rule)}</span></div>` : "";
  const now = new Date().toLocaleString("en-GB", { timeZone: "Asia/Karachi", weekday: "short", day: "numeric", month: "short", hour: "numeric", minute: "2-digit", hour12: true });
  const rep = r.report ? `<div class="card news"><div class="mast"><span>Karachi weather bulletin</span><span>${esc(now)}</span></div><h2>${esc(r.report.headline)}</h2><p>${esc(r.report.body)}</p>
      <div class="foot">Written ${esc(r.report.when)}${r.report.source ? `, by ${r.report.source === "llm" ? "the AI agent" : "standard wording"}` : ""}</div></div>`
    : `<div class="card empty">The first bulletin is written at 6 am Karachi time or when a new alert appears.</div>`;
  const earlier = r.earlier.length ? `<details><summary>Earlier bulletins (${r.earlier.length})</summary>${r.earlier.map(e => `<div style="margin-top:10px"><b>${esc(e.headline)}</b><div class="mut">${esc(e.when)}</div><div>${esc(e.body)}</div></div>`).join("")}</details>` : "";
  return al + rep + earlier;
}

/* ---------- DRIFT ---------- */
function tDrift() {
  const d = S.drift;
  if (!d || d.empty) return `<div class="card empty">No drift checks yet. They run every hour.</div>`;
  const tile = (l, v, cls = "") => `<div class="m"><div class="l">${l}</div><div class="v st ${cls}" style="font-size:22px">${esc(v)}</div></div>`;
  const mrows = d.model_rows.map(r => `<tr><td class="tx">${esc(r.name)}</td><td class="tx st ${r.status}">${esc(r.status_txt)}</td><td>${esc(r.checked)}</td><td>${esc(r.errors)}</td><td>${esc(r.ratio)}</td></tr>`).join("");
  const srows = d.scores.map(r => `<tr><td class="tx">${esc(r.feature)}</td><td>${dash(r.psi)}</td><td>${dash(r.thr)}</td><td>${dash(r.ks)}</td><td class="tx">${r.drifted ? "Yes" : "No"}</td></tr>`).join("");
  const ev = d.events.map(e => `<tr><td>${esc(e.when)}</td><td class="tx">${esc(e.data)}</td><td class="tx">${esc(e.model)}</td><td>${e.features}</td><td class="tx">${esc(e.action)}</td></tr>`).join("");
  const vr = d.validation.map(r => `<tr><td class="tx">${esc(r.name)}</td><td class="tx">${esc(r.used)}</td><td>${esc(r.model)}</td><td>${esc(r.guess)}</td><td>${esc(r.gain)}</td></tr>`).join("");
  const lc = d.live_check.map(r => `<tr><td class="tx">${esc(r.name)}</td><td>${r.checked}</td><td>${esc(r.model)}</td><td>${esc(r.guess)}</td><td>${esc(r.live)}</td><td>${esc(r.valid)}</td><td class="tx">${esc(r.result)}</td></tr>`).join("");
  const c = S.calls[ui.calls];
  const bad = c.bad.map(b => `<tr><td>${esc(b.when)}</td><td class="tx">${esc(b.agent)}</td><td class="tx">${esc(b.model)}</td><td class="tx">${esc(b.reason)}</td><td class="tx">${esc(b.details)}</td></tr>`).join("");
  return `<div class="k4">${tile("Data drift", d.data_txt, d.data_state)}${tile("Features drifted", d.drifted)}${tile("Model drift", d.model_txt, d.model_state)}${tile("Last check", d.last)}</div>
    <div class="mut" style="margin:-6px 0 14px">Action: ${esc(d.action)}</div>
    <div class="card"><h3>Data drift: live features against training features</h3>
      ${d.psi_fig ? `<div id="psi" class="plot" style="height:300px"></div>
      <details style="margin-top:14px"><summary>Feature scores</summary>${table(["Feature", "PSI", "Threshold", "KS p-value", "Drifted"], srows, ["tx"])}</details>
      <details><summary>Compare a feature</summary><select id="cmp">${d.features.map(f => `<option value="${f.key}">${esc(f.label)}</option>`).join("")}</select><div id="cmpplot" class="plot" style="height:280px"></div></details>`
      : `<div class="empty">Needs at least 200 training rows and 100 live rows.</div>`}</div>
    <div class="card"><h3>Model drift: recent forecast error against validation error</h3>
      ${mrows ? table(["Measurement", "Status", "Checked", "Error recent / validation", "Ratio"], mrows, ["tx", "tx"]) : '<div class="empty">Collecting forecasts to compare.</div>'}
      <div class="mut" style="margin-top:8px">${esc(d.rule)}</div>
      ${d.rolling.length ? `<div style="margin-top:14px">${chips(d.rolling.map(r => [r.key, r.label]), ui.roll || d.rolling[0].key, "roll")}<div id="rollplot" class="plot" style="height:280px"></div></div>` : ""}</div>
    ${d.over_time ? `<div class="card"><h3>Features drifted over time</h3><div id="otplot" class="plot" style="height:240px"></div></div>` : ""}
    ${d.events.length ? `<div class="card"><h3>Drift events</h3>${table(["When", "Data", "Model", "Features", "Action"], ev, ["", "tx", "tx", "", "tx"])}</div>` : ""}
    <details><summary>Model validation</summary>${table(["Measurement", "Used", "Model error", "Simple-guess error", "Improvement"], vr, ["tx", "tx"])}</details>
    ${lc ? `<details><summary>Live check on real readings</summary>${table(["Measurement", "Checked", "Model error", "Simple-guess error", "Live", "Validation", "Result"], lc, ["tx", "", "", "", "", "", "tx"])}</details>` : ""}
    <div class="card"><h3>Agent calls<span class="seg" id="seg">${[["day", "24 hours"], ["week", "7 days"], ["all", "All time"]].map(([k, n]) => `<button data-calls="${k}" class="${ui.calls === k ? "on" : ""}">${n}</button>`).join("")}</span></h3>
      <div class="health ${c.kind}">${esc(c.text)}</div>
      <div class="k4"><div class="m"><div class="l">Calls</div><div class="v">${c.total}</div></div><div class="m"><div class="l">Worked</div><div class="v">${esc(c.rate)}</div></div><div class="m"><div class="l">Failed</div><div class="v">${c.failed}</div></div><div class="m"><div class="l">Typical speed</div><div class="v">${esc(c.speed)}</div></div></div>
      <h4 style="margin:6px 0 10px">Failed agent calls</h4>
      ${bad ? table(["When", "Agent", "Model", "Reason", "Details"], bad, ["", "tx", "tx", "tx", "tx"]) : '<div class="mut">No failed calls in this period.</div>'}</div>`;
}
async function aDrift() {
  const d = S.drift; if (!d || d.empty) return;
  plot("psi", d.psi_fig); plot("otplot", d.over_time);
  const sel = $("#cmp");
  if (sel) { const go = async () => { const el = $("#cmpplot"); try { const f = (await api(`/api/drift/compare?feature=${sel.value}`)).fig; if (f) { el.textContent = ""; plot("cmpplot", f); } else { if (window.Plotly) Plotly.purge(el); el.innerHTML = '<div class="empty">Not enough data to compare this feature yet.</div>'; } } catch (e) { el.innerHTML = '<div class="empty">Could not load the comparison.</div>'; } }; sel.onchange = go; $$("details").forEach(x => x.addEventListener("toggle", () => { if (x.open && x.contains(sel)) go(); })); }
  if (d.rolling.length) {
    ui.roll = ui.roll || d.rolling[0].key;
    const draw = async () => { try { plot("rollplot", (await api(`/api/drift/rolling?metric=${ui.roll}`)).fig); } catch (e) { } };
    $$("[data-roll]").forEach(b => b.onclick = () => { ui.roll = b.dataset.roll; $$("[data-roll]").forEach(x => x.classList.toggle("on", x === b)); draw(); }); draw();
  }
  $$("[data-calls]").forEach(b => b.onclick = () => { ui.calls = b.dataset.calls; renderPanel(false); });
}

/* ---------- EDA ---------- */
function tEda() { return `<div class="card"><h3>Exploratory data analysis</h3>${chips(EM, ui.eda, "eda")}</div><div id="edabody"><div class="skel" style="height:260px"></div></div>`; }
async function aEda() {
  $$("[data-eda]").forEach(b => b.onclick = () => { ui.eda = b.dataset.eda; $$("[data-eda]").forEach(x => x.classList.toggle("on", x === b)); loadEda(); });
  loadEda();
}
async function loadEda() {
  let r; try { r = await api(`/api/eda?metric=${ui.eda}`); } catch (e) { $("#edabody").innerHTML = '<div class="card empty">Could not load this view. Try again.</div>'; return; }
  if (r.empty) { $("#edabody").innerHTML = '<div class="card empty">No stored data yet.</div>'; return; }
  $("#edabody").innerHTML = `<div class="k5">${r.kpis.map(k => `<div class="m"><div class="l">${k[0]}</div><div class="v" style="font-size:22px">${esc(k[1])}</div></div>`).join("")}</div>
    <div class="g21"><div class="card"><h3>Statistics</h3>${table(["Statistic", "Value"], r.stats.map(s => `<tr><td class="tx">${esc(s[0])}</td><td>${esc(s[1])}</td></tr>`).join(""), ["tx"])}</div>
      <div class="card"><h3>Over time</h3><div id="e-ts" class="plot"></div></div></div>
    <div class="g2"><div class="card"><h3>Distribution</h3><div id="e-hist" class="plot"></div></div><div class="card"><h3>Spread</h3><div id="e-box" class="plot"></div></div></div>
    <div class="g2"><div class="card"><h3>Daily pattern</h3><div id="e-hourly" class="plot"></div></div><div class="card"><h3>Weekly pattern</h3><div id="e-weekday" class="plot"></div></div></div>
    ${r.figs.acf ? `<div class="card"><h3>Memory: how much does today look like earlier hours?</h3><div id="e-acf" class="plot"></div></div>` : ""}
    <div class="card"><h3>How the six metrics relate</h3><div id="e-heat" class="plot"></div></div>`;
  ["ts", "hist", "box", "hourly", "weekday", "acf", "heat"].forEach(k => r.figs[k] && plot("e-" + k, r.figs[k]));
}

/* ---------- EXPLAINABILITY ---------- */
function tExplain() { return `<div class="card"><h3>Why does the model forecast what it forecasts?</h3><div id="xchips"></div><div class="mut" id="xcap"></div></div><div id="xbody"></div>`; }
async function aExplain() {
  if (!xaiIndex) { try { xaiIndex = (await api("/api/explain")).index; } catch (e) { xaiIndex = []; } }
  if (!xaiIndex.length) { $("#xbody").innerHTML = '<div class="card empty">No explanations found. Run explain.py once and commit the files in web/explain.</div>'; return; }
  ui.xai = ui.xai && xaiIndex.some(x => x.key === ui.xai) ? ui.xai : xaiIndex[0].key;
  $("#xchips").innerHTML = chips(xaiIndex.map(x => [x.key, x.label]), ui.xai, "xai");
  $$("[data-xai]").forEach(b => b.onclick = () => { ui.xai = b.dataset.xai; $$("[data-xai]").forEach(x => x.classList.toggle("on", x === b)); loadX(); });
  loadX();
}
async function loadX() {
  const meta = xaiIndex.find(x => x.key === ui.xai); $("#xcap").textContent = `Model explained: ${meta.model}. Features are the hourly readings and their lags and averages.`;
  let r; try { r = (await api(`/api/explain?metric=${ui.xai}`)).data; } catch (e) { r = null; }
  if (!r) { $("#xbody").innerHTML = '<div class="card empty">No explanation for this metric.</div>'; return; }
  $("#xbody").innerHTML = `<div class="g2"><div class="card"><h3>SHAP: most important features</h3><div id="x1" class="plot"></div></div><div class="card"><h3>SHAP: direction of impact</h3><div id="x2" class="plot"></div></div></div>
    ${r.lime ? `<div class="card"><h3>LIME</h3><div class="mut" style="margin-bottom:8px">${esc(r.lime_title)}</div><div id="x3" class="plot"></div></div>` : ""}`;
  plot("x1", r.shap_bar); plot("x2", r.shap_dir); plot("x3", r.lime);
}

/* ---------- panel router ---------- */
const VIEWS = { forecast: [tForecast, aForecast], alerts: [tAlerts, aAlerts], reports: [tReports, null], drift: [tDrift, aDrift], eda: [tEda, aEda], explain: [tExplain, aExplain] };
function renderPanel(animate) {
  const y = window.scrollY, [html, after] = VIEWS[tab], p = $("#panel");
  p.innerHTML = html(); p.style.animation = "none"; if (animate) { void p.offsetWidth; p.style.animation = ""; }
  if (after) after();
  if (!animate) window.scrollTo(0, y);
}
function renderAll() { renderSide(); renderTop(); renderBoxes(); renderPanel(false); }

/* ---------- polling: quiet after the first load ---------- */
async function fetchState() {
  try {
    const r = await fetch("/api/state"); const raw = await r.text();
    const j = JSON.parse(raw);
    if (!j.ready) { $("#sync-text").textContent = j.error ? "Waiting for Hopsworks" : "Loading the latest data"; return; }
    if (raw !== lastRaw) {
      lastRaw = raw; S = j;
      if (document.activeElement && document.activeElement.tagName === "SELECT") { renderSide(); renderTop(); renderBoxes(); } else renderAll();
    }
  } catch (e) { const t = $("#sync-text"); if (t) t.textContent = "Connection lost, retrying"; }
}
async function loop() { await fetchState(); setTimeout(loop, S ? 60000 : 3000); }
window.addEventListener("load", loop);
