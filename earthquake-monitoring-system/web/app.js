// app.js - the earthquake web app.
//
// Three things happen here:
//   1. Dashboard: reads the pipeline file (data/earthquakes.json) or, if it is
//      missing, the live USGS feed, and draws the exploratory charts.
//   2. Predict:   runs MagnitudeNet in the browser from the weights exported
//      by export_web_assets.py (data/model_export.json).
//   3. Experiments: shows what MLflow tracked, from data/mlflow_runs.json
//      (the parent run, its 10 Optuna trials, metrics and learning curves).

const LIVE_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson";
const SNAPSHOT_URL = "data/earthquakes.json";

let allQuakes = [];
const charts = {};

const $ = (id) => document.getElementById(id);
const num = new Intl.NumberFormat("en-US");
const dayFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
const whenFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "UTC" });

Chart.defaults.font.family = "'Source Sans 3', 'Segoe UI', system-ui, sans-serif";
Chart.defaults.font.size = 12.5;
Chart.defaults.color = "#5c6b80";

// ---------- small helpers ----------
function magColor(m) {
  if (m < 2) return "#8fb8c9";
  if (m < 4) return "#3f86a8";
  if (m < 5) return "#e3a23b";
  if (m < 6) return "#e0663c";
  return "#c4243b";
}
const regionOf = (place) => place.split(",").pop().trim();
const dayKey = (t) => new Date(t).toISOString().slice(0, 10);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
function correlation(a, b) {
  const n = a.length, ma = a.reduce((x, y) => x + y, 0) / n, mb = b.reduce((x, y) => x + y, 0) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  return sab / Math.sqrt(saa * sbb) || 0;
}
function countBy(list, keyFn) {
  const out = {};
  list.forEach((e) => { const k = keyFn(e); out[k] = (out[k] || 0) + 1; });
  return out;
}
// Compact formatting for hyperparameters: 0.007568292 -> "0.00757", 3e-5 -> "3.1e-5".
function fmtNum(v) {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1) return String(Math.round(v * 100) / 100);
  if (a >= 1e-3) return String(Math.round(v * 1e5) / 1e5);
  return v.toExponential(1);
}
const f3 = (v) => (v == null ? "–" : Number(v).toFixed(3));

// =====================================================================
// 1. DASHBOARD (same as before, small tidy-ups)
// =====================================================================
function fromGeoJSON(geo) {
  return geo.features
    .filter((f) => f.properties.mag != null && f.properties.place && f.geometry.coordinates[2] != null)
    .map((f) => ({
      id: f.id,
      place: f.properties.place,
      region: regionOf(f.properties.place),
      magnitude: f.properties.mag,
      depth_km: f.geometry.coordinates[2],
      longitude: f.geometry.coordinates[0],
      latitude: f.geometry.coordinates[1],
      time: f.properties.time,
      tsunami: f.properties.tsunami,
    }));
}

async function loadData(forceLive) {
  if (!forceLive) {
    try {
      const res = await fetch(SNAPSHOT_URL, { cache: "no-cache" });
      if (res.ok) {
        const snap = await res.json();
        if (Array.isArray(snap.earthquakes) && snap.earthquakes.length) {
          return { rows: snap.earthquakes, label: "pipeline file from " + new Date(snap.generated_at).toLocaleString() };
        }
      }
    } catch (err) { /* no snapshot, fall through to the live feed */ }
  }
  const res = await fetch(LIVE_URL);
  if (!res.ok) throw new Error("USGS answered with status " + res.status);
  return { rows: fromGeoJSON(await res.json()), label: "live from USGS, loaded " + new Date().toLocaleTimeString() };
}

function currentQuakes() {
  const minMag = Number($("minMag").value);
  const text = $("search").value.trim().toLowerCase();
  return allQuakes.filter((e) => e.magnitude >= minMag && (!text || e.place.toLowerCase().includes(text)));
}

function drawTrace(list) {
  const c = $("trace"), dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  const t0 = list.reduce((m, e) => Math.min(m, e.time), Infinity);
  const t1 = list.reduce((m, e) => Math.max(m, e.time), -Infinity);
  const mid = (h - 16) / 2;

  g.strokeStyle = "#c3cdd9";
  g.beginPath(); g.moveTo(0, mid); g.lineTo(w, mid); g.stroke();

  [...list].sort((a, b) => a.magnitude - b.magnitude).forEach((e) => {
    const x = 6 + ((e.time - t0) / (t1 - t0 || 1)) * (w - 12);
    const reach = Math.max(1, ((e.magnitude + 1) / 8) * (mid - 2));
    g.strokeStyle = magColor(e.magnitude);
    g.globalAlpha = e.magnitude >= 4 ? 1 : 0.6;
    g.lineWidth = e.magnitude >= 5 ? 2.5 : 1;
    g.beginPath(); g.moveTo(x, mid - reach); g.lineTo(x, mid + reach); g.stroke();
  });

  g.globalAlpha = 1;
  g.fillStyle = "#5c6b80"; g.font = "12px sans-serif";
  g.textAlign = "left"; g.fillText(dayFmt.format(t0), 6, h - 3);
  g.textAlign = "right"; g.fillText(dayFmt.format(t1), w - 6, h - 3);
}

function makeChart(id, config) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($(id), config);
}
function axes(x, y) {
  return {
    responsive: true, maintainAspectRatio: false, animation: false,
    plugins: { legend: { display: false } },
    scales: { x: { title: { display: true, text: x } }, y: { title: { display: true, text: y }, beginAtZero: true } },
  };
}
function pointTooltip() {
  return { callbacks: { label: (ctx) => `M ${ctx.raw.q.magnitude.toFixed(1)} - ${ctx.raw.q.place}` } };
}

function renderFacts(list) {
  const top = list.reduce((a, b) => (b.magnitude > a.magnitude ? b : a));
  const days = Object.keys(countBy(list, (e) => dayKey(e.time))).length;
  const tsunamis = list.filter((e) => e.tsunami === 1).length;
  const facts = [
    [num.format(list.length), `earthquakes, about ${num.format(Math.round(list.length / days))} a day`],
    ["M " + top.magnitude.toFixed(1), "was the strongest, " + esc(top.place)],
    [Math.round(median(list.map((e) => e.depth_km))) + " km", "typical depth (the median)"],
    [num.format(tsunamis), "had a tsunami warning"],
  ];
  $("facts").innerHTML = facts.map(([n, t]) => `<div><dt>${n}</dt><dd>${t}</dd></div>`).join("");
  $("lede").innerHTML =
    `${num.format(list.length)} earthquakes were recorded worldwide. The strongest, a magnitude ${top.magnitude.toFixed(1)}, ` +
    `struck ${esc(top.place)} on ${dayFmt.format(top.time)}.`;
}

function renderCharts(list) {
  // 1. magnitude histogram (bins of 0.5)
  const bins = countBy(list, (e) => Math.floor(e.magnitude * 2) / 2);
  const keys = Object.keys(bins).map(Number).sort((a, b) => a - b);
  makeChart("cMag", {
    type: "bar",
    data: { labels: keys.map((k) => k.toFixed(1)), datasets: [{ data: keys.map((k) => bins[k]), backgroundColor: keys.map(magColor) }] },
    options: axes("Magnitude (bins of 0.5)", "Earthquakes"),
  });
  const small = list.filter((e) => e.magnitude < 3).length / list.length;
  $("n1").textContent = `${Math.round(small * 100)}% of them were below magnitude 3, which most people would not feel.`;

  // 2. top regions
  const regions = Object.entries(countBy(list, (e) => e.region)).sort((a, b) => b[1] - a[1]).slice(0, 10);
  makeChart("cReg", {
    type: "bar",
    data: { labels: regions.map((r) => r[0]), datasets: [{ data: regions.map((r) => r[1]), backgroundColor: "#3f86a8" }] },
    options: { ...axes("Earthquakes", ""), indexAxis: "y" },
  });
  $("n2").textContent = regions.length ? `${regions[0][0]} came first with ${num.format(regions[0][1])} earthquakes.` : "";

  // 3. per day
  const perDay = countBy(list, (e) => dayKey(e.time));
  const days = Object.keys(perDay).sort();
  makeChart("cDay", {
    type: "line",
    data: { labels: days.map((d) => dayFmt.format(new Date(d))), datasets: [{ data: days.map((d) => perDay[d]), borderColor: "#2f6f8f", backgroundColor: "rgba(63,134,168,.15)", fill: true, tension: 0.25, pointRadius: 2 }] },
    options: axes("Day (UTC)", "Earthquakes"),
  });
  const busiest = days.reduce((a, b) => (perDay[b] > perDay[a] ? b : a));
  $("n3").textContent = `The busiest day was ${dayFmt.format(new Date(busiest))} with ${num.format(perDay[busiest])}. The first and last days may be partial.`;

  // 4. depth vs magnitude
  makeChart("cDepth", {
    type: "scatter",
    data: { datasets: [{ data: list.map((e) => ({ x: e.depth_km, y: e.magnitude, q: e })), parsing: false, pointRadius: 2, pointBackgroundColor: list.map((e) => magColor(e.magnitude)) }] },
    options: { ...axes("Depth (km)", "Magnitude"), plugins: { legend: { display: false }, tooltip: pointTooltip() } },
  });
  const r = correlation(list.map((e) => e.depth_km), list.map((e) => e.magnitude));
  const shallow = list.filter((e) => e.depth_km < 70).length / list.length;
  $("n4").textContent = `${Math.round(shallow * 100)}% were shallower than 70 km. The depth-magnitude correlation is ${r.toFixed(2)}, so depth alone says little about strength.`;

  // 5. world map as a scatter of longitude / latitude
  makeChart("cMap", {
    type: "scatter",
    data: { datasets: [{
      data: list.map((e) => ({ x: e.longitude, y: e.latitude, q: e })), parsing: false,
      pointRadius: list.map((e) => 1.5 + Math.max(0, e.magnitude - 2) * 1.1),
      pointBackgroundColor: list.map((e) => magColor(e.magnitude)),
      pointBorderColor: list.map((e) => (e.tsunami ? "#16213a" : "transparent")),
      pointBorderWidth: list.map((e) => (e.tsunami ? 2 : 0)),
    }] },
    options: { ...axes("Longitude", "Latitude"), scales: {
      x: { min: -180, max: 180, title: { display: true, text: "Longitude" } },
      y: { min: -90, max: 90, title: { display: true, text: "Latitude" } } },
      plugins: { legend: { display: false }, tooltip: pointTooltip() } },
  });
  $("n5").textContent = "Dots are sized and coloured by magnitude. Dark outlines mark tsunami warnings. Notice how the dots trace the plate boundaries, especially around the Pacific.";
}

function renderTable(list) {
  const rows = list.filter((e) => !$("onlyTsunami").checked || e.tsunami === 1)
    .sort((a, b) => b.magnitude - a.magnitude).slice(0, 15);
  $("rows").innerHTML = rows.length
    ? rows.map((e) => `<tr><td class="mag" style="color:${magColor(e.magnitude)}">${e.magnitude.toFixed(1)}</td><td>${esc(e.place)}</td>` +
        `<td>${whenFmt.format(e.time)}</td><td>${Math.round(e.depth_km)} km</td><td>${e.tsunami ? '<span class="pill">Warning</span>' : "No"}</td></tr>`).join("")
    : `<tr><td colspan="5">No earthquakes with a tsunami warning in this selection.</td></tr>`;
}

function render() {
  $("minMagOut").textContent = Number($("minMag").value).toFixed(1);
  const list = currentQuakes();
  $("dash").hidden = !list.length;
  $("empty").hidden = list.length > 0;
  $("trace").style.visibility = list.length ? "visible" : "hidden";
  if (!list.length) return;
  renderFacts(list);
  drawTrace(list);
  renderCharts(list);
  renderTable(list);
}

async function start(forceLive) {
  $("status").textContent = "Loading earthquake data…";
  try {
    const { rows, label } = await loadData(forceLive);
    allQuakes = rows;
    $("status").textContent = "Data source: " + label;
    render();
  } catch (err) {
    $("status").textContent = "Could not load the data (" + err.message + "). Check your connection, then press Reload live data.";
  }
}

$("minMag").addEventListener("input", () => { clearTimeout(start._t); start._t = setTimeout(render, 150); });
$("search").addEventListener("input", () => { clearTimeout(start._t); start._t = setTimeout(render, 150); });
$("onlyTsunami").addEventListener("change", () => renderTable(currentQuakes()));
$("reload").addEventListener("click", () => start(true));
window.addEventListener("resize", () => { const list = currentQuakes(); if (list.length) drawTrace(list); });

start(false);

// =====================================================================
// 2. TABS
// =====================================================================
const TABS = ["dashboard", "predict", "experiments", "pipeline"];

function showTab(name) {
  if (!TABS.includes(name)) name = "dashboard";
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  TABS.forEach((t) => { $("view-" + t).hidden = (t !== name); });
  if (name === "dashboard") {
    const list = currentQuakes();
    if (list.length) drawTrace(list);   // the canvas sizes to zero while hidden
  }
  if (name === "predict" && !predict.ready) predict.init();
  if (name === "experiments" && !experiments.ready) experiments.init();
  history.replaceState(null, "", "#" + name);
}

document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
document.querySelectorAll("[data-goto]").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.goto)));

// =====================================================================
// 3. PREDICT - MagnitudeNet running in the browser
// =====================================================================
// The exported file holds: the preprocessing numbers (medians, scaler mean
// and scale per numeric feature, the region category list) and the three
// weight matrices. The maths below mirrors torch_ml.py exactly: standardise,
// one-hot the region, then three Linear layers with ReLU in between.
const predict = {
  ready: false, model: null, picked: null,

  async init() {
    try {
      const res = await fetch("data/model_export.json", { cache: "no-cache" });
      if (!res.ok) throw new Error("model export HTTP " + res.status);
      this.model = await res.json();
      this.buildRegionSelect();
      $("pRegion").value = "CA";   // match the default slider location
      this.wire();
      this.update();
      $("predictLoading").hidden = true;
      $("predictBody").hidden = false;
      this.ready = true;
      this.renderCompareChart();
    } catch (err) {
      $("predictLoading").textContent = "Could not load the model export (" + err.message + "). Run python export_web_assets.py and reload.";
    }
  },

  buildRegionSelect() {
    const P = this.model.preprocessing;
    const options = P.region_categories.map((c) => {
      const label = c === "infrequent_sklearn" ? "Rare region (shared bucket)" : c;
      return `<option value="${esc(c)}">${esc(label)}</option>`;
    });
    options.push(`<option value="__unknown__">Unseen region (all-zero encoding)</option>`);
    $("pRegion").innerHTML = options.join("");
  },

  wire() {
    const sync = (slider, out, digits) => {
      $(out).textContent = Number($(slider).value).toFixed(digits);
      $(slider).addEventListener("input", () => {
        $(out).textContent = Number($(slider).value).toFixed(digits);
        this.update();
      });
    };
    sync("pDepth", "pDepthOut", 0);
    sync("pLat", "pLatOut", 1);
    sync("pLon", "pLonOut", 1);
    $("pRegion").addEventListener("change", () => this.update());
    $("surprise").addEventListener("click", () => this.pickRealQuake());
    $("resetInputs").addEventListener("click", () => this.reset());
  },

  // Same four inputs the model was trained on, encoded the same way.
  buildVector(depth, lat, lon, region) {
    const P = this.model.preprocessing;
    const values = [depth, lat, lon].map((v, i) => {
      if (v == null || Number.isNaN(v)) v = P.numeric_median[i];
      return (v - P.numeric_mean[i]) / P.numeric_scale[i];
    });
    const cats = P.region_categories;
    const onehot = new Array(cats.length).fill(0);
    if (cats.includes(region)) {
      onehot[cats.indexOf(region)] = 1;
    } else if ((P.region_infrequent || []).includes(region)) {
      onehot[cats.length - 1] = 1;   // rare region -> the shared bucket column
    } // else: unseen region -> all zeros (handle_unknown="ignore")
    return values.concat(onehot);
  },

  run(vector) {
    let a = Float32Array.from(vector);
    const layers = this.model.layers;
    for (let l = 0; l < layers.length; l++) {
      const { W, b, units } = layers[l];
      const out = new Float32Array(units);
      for (let j = 0; j < units; j++) {
        let s = b[j];
        const row = W[j];
        for (let i = 0; i < a.length; i++) s += row[i] * a[i];
        out[j] = l < layers.length - 1 ? Math.max(0, s) : s;   // ReLU except the output
      }
      a = out;
    }
    return a[0];
  },

  magClass(m) {
    if (m < 2) return ["Micro", "#e4ebf2", "#16213a"];
    if (m < 4) return ["Minor", "#dde6ee", "#16213a"];
    if (m < 5) return ["Light", "#f7e8cf", "#8a5a12"];
    if (m < 6) return ["Moderate", "#fbe3d5", "#a34a1d"];
    if (m < 7) return ["Strong", "#fbe3e6", "#a0182d"];
    if (m < 8) return ["Major", "#f6cfd4", "#8e1626"];
    return ["Great", "#c4243b", "#ffffff"];
  },

  update() {
    const depth = Number($("pDepth").value);
    const lat = Number($("pLat").value);
    const lon = Number($("pLon").value);
    const region = $("pRegion").value;
    const mag = this.run(this.buildVector(depth, lat, lon, region));

    const shown = Math.max(0, mag);
    $("predMag").textContent = shown.toFixed(2);
    $("predMag").parentElement.querySelector("span:first-child").style.color = magColor(Math.min(shown, 7));
    const [label, bg, fg] = this.magClass(shown);
    const pill = $("predClass");
    pill.textContent = label + " earthquake";
    pill.style.background = bg; pill.style.color = fg;
    $("gaugeMarker").style.left = Math.min(shown / 8, 1) * 100 + "%";

    if (this.picked) {
      const e = this.picked;
      const delta = Math.abs(mag - e.magnitude);
      $("compareActual").hidden = false;
      $("actualLine").innerHTML =
        `${esc(e.place)} on ${dayFmt.format(e.time)} actually came in at <b>M ${e.magnitude.toFixed(1)}</b> ` +
        `(depth ${Math.round(e.depth_km)} km). The model missed by <span class="delta">${delta.toFixed(2)}</span>.`;
    }
  },

  async pickRealQuake() {
    if (!allQuakes.length) {
      try { allQuakes = (await loadData(false)).rows; } catch (err) { /* fall through */ }
    }
    if (!allQuakes.length) { $("pickedNote").textContent = "No earthquake data available to pick from right now."; $("pickedNote").hidden = false; return; }
    const e = allQuakes[Math.floor(Math.random() * allQuakes.length)];
    this.picked = e;
    $("pDepth").value = Math.min(700, Math.max(0, Math.round(e.depth_km)));
    $("pLat").value = e.latitude.toFixed(1);
    $("pLon").value = e.longitude.toFixed(1);
    $("pDepthOut").textContent = $("pDepth").value;
    $("pLatOut").textContent = e.latitude.toFixed(1);
    $("pLonOut").textContent = e.longitude.toFixed(1);

    const P = this.model.preprocessing;
    const sel = $("pRegion");
    if (P.region_categories.includes(e.region)) sel.value = e.region;
    else if (P.region_infrequent.includes(e.region)) sel.value = "infrequent_sklearn";
    else sel.value = "__unknown__";

    $("pickedNote").hidden = false;
    $("pickedNote").innerHTML =
      `Picked a real quake from the dataset: <b>M ${e.magnitude.toFixed(1)}</b>, ${esc(e.place)} ` +
      `(${whenFmt.format(e.time)} UTC). Region <b>${esc(e.region)}</b> ` +
      `${sel.value === "infrequent_sklearn" ? "is rare, so it goes to the shared bucket the encoder learned" : sel.value === "__unknown__" ? "was not in the training data" : "is a frequent region"}.`;
    this.update();
  },

  reset() {
    this.picked = null;
    $("pDepth").value = 10; $("pLat").value = 38.8; $("pLon").value = -122.8;
    $("pDepthOut").textContent = "10"; $("pLatOut").textContent = "38.8"; $("pLonOut").textContent = "-122.8";
    $("pRegion").value = "CA";
    $("pickedNote").hidden = true;
    $("compareActual").hidden = true;
    this.update();
  },

  renderCompareChart() {
    if (this.model.verified) {
      $("predCompareNote").textContent =
        `On the ${num.format(this.model.verified.test_rows)} held-out test rows the exported network reproduces the ` +
        `recorded MAE of ${this.model.verified.test_mae_recorded.toFixed(3)} exactly - the browser runs the same model torch_ml.py saved.`;
    }
    makeChart("cPredCompare", testCompareConfig());
  },
};

// =====================================================================
// 4. EXPERIMENTS - the MLflow history
// =====================================================================
function testCompareConfig() {
  return {
    type: "bar",
    data: {
      labels: ["MAE (average miss)", "RMSE"],
      datasets: [
        { label: "sklearn forest (Project 2)", data: [SK_RESULTS.test_mae, SK_RESULTS.test_rmse], backgroundColor: "#2f6f8f" },
        { label: "PyTorch net (Project 3)", data: [TORCH_RES.test_mae, TORCH_RES.test_rmse], backgroundColor: "#e0663c" },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false, animation: false,
      plugins: { legend: { position: "bottom" } },
      scales: {
        x: { title: { display: false } },
        y: { beginAtZero: true, title: { display: true, text: "magnitude units" } },
      },
    },
  };
}

let SK_RESULTS = { test_mae: 0.357, test_rmse: 0.499, test_r2: 0.819 };
let TORCH_RES = { test_mae: 0.517, test_rmse: 0.703, test_r2: 0.639 };

const experiments = {
  ready: false, ml: null,

  async init() {
    try {
      const [ml, torch, sk] = await Promise.all([
        fetch("data/mlflow_runs.json", { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); }),
        fetch("data/torch_results.json", { cache: "no-cache" }).then((r) => r.json()),
        fetch("data/ml_results.json", { cache: "no-cache" }).then((r) => r.json()),
      ]);
      this.ml = ml;
      TORCH_RES = torch; SK_RESULTS = sk;
      this.renderFacts();
      $("expLoading").hidden = true;
      $("expBody").hidden = false;
      this.renderTrials();
      this.renderCurves();
      this.renderRun();
      this.renderCompare();
      this.ready = true;
    } catch (err) {
      $("expLoading").textContent = "Could not load the MLflow export (" + err.message + "). Run python export_web_assets.py and reload.";
    }
  },

  renderFacts() {
    const best = this.ml.trials.reduce((a, b) => (b.best_val_mae < a.best_val_mae ? b : a));
    const m = this.ml.parent_run.metrics;
    const facts = [
      ["1 + " + this.ml.trials.length, `MLflow runs: the parent + ${this.ml.trials.length} Optuna trials`],
      ["trial " + best.number, `won the tuning, validation MAE ${best.best_val_mae.toFixed(3)}`],
      [f3(m.test_mae), "test MAE - the average miss on held-out data"],
      [f3(m.test_r2), "test R² (the forest reached " + f3(SK_RESULTS.test_r2) + ")"],
      [Math.round(this.ml.parent_run.duration_s) + " s", "wall-clock for the whole study, start to finish"],
    ];
    $("expFacts").innerHTML = facts.map(([n, t]) => `<div><dt>${n}</dt><dd>${t}</dd></div>`).join("");
  },

  renderTrials() {
    const trials = this.ml.trials;
    const best = trials.reduce((a, b) => (b.best_val_mae < a.best_val_mae ? b : a));
    $("bestTrialNo").textContent = best.number;
    $("trialRows").innerHTML = trials.map((t) => {
      const p = t.params;
      const cells = [
        `<td>${t.number}${t === best ? '<span class="badge-best">winner</span>' : ""}</td>`,
        `<td class="num">${p.hidden_units}</td>`,
        `<td class="num">${Number(p.dropout).toFixed(3)}</td>`,
        `<td class="num">${fmtNum(Number(p.lr))}</td>`,
        `<td class="num">${fmtNum(Number(p.weight_decay))}</td>`,
        `<td class="num"><b>${t.best_val_mae.toFixed(3)}</b></td>`,
        `<td class="num">${t.best_epoch}</td>`,
        `<td class="num">${t.n_epochs}</td>`,
        `<td class="num">${t.duration_s.toFixed(1)}</td>`,
      ].join("");
      return `<tr${t === best ? ' class="best-row"' : ""}>${cells}</tr>`;
    }).join("");

    const floor = Math.min(...trials.map((t) => t.best_val_mae));
    makeChart("cTrials", {
      type: "bar",
      data: {
        labels: trials.map((t) => "trial " + t.number),
        datasets: [{ data: trials.map((t) => t.best_val_mae), backgroundColor: trials.map((t) => (t === best ? "#e3a23b" : "#3f86a8")) }],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        plugins: { legend: { display: false }, tooltip: { callbacks: {
          label: (ctx) => {
            const t = trials[ctx.dataIndex];
            return `val MAE ${t.best_val_mae.toFixed(3)} · width ${t.params.hidden_units} · lr ${fmtNum(Number(t.params.lr))} · dropout ${Number(t.params.dropout).toFixed(2)}`;
          },
        } } },
        scales: {
          x: { title: { display: true, text: "Optuna trial (in the order the study tried them)" } },
          y: { title: { display: true, text: "Validation MAE" }, suggestedMin: Math.max(0, floor - 0.03) },
        },
      },
    });
  },

  renderCurves() {
    const sel = $("curveSelect");
    const options = this.ml.trials.map((t) =>
      `<option value="t${t.number}">Trial ${t.number} - val MAE ${t.best_val_mae.toFixed(3)}</option>`);
    options.push(`<option value="parent">Final retraining (parent run)</option>`);
    sel.innerHTML = options.join("");
    sel.addEventListener("change", () => this.drawCurves());
    this.drawCurves();
  },

  drawCurves() {
    const key = $("curveSelect").value;
    const run = key === "parent" ? this.ml.parent_run : this.ml.trials[Number(key.slice(1))];
    const c = run.curves;
    makeChart("cCurves", {
      type: "line",
      data: {
        labels: c.train_loss.step,
        datasets: [
          { label: "Training loss (MSE)", data: c.train_loss.value, borderColor: "#2f6f8f", backgroundColor: "rgba(47,111,143,.12)", fill: true, tension: 0.25, pointRadius: 0, borderWidth: 2, yAxisID: "y" },
          { label: "Validation MAE", data: c.val_mae.value, borderColor: "#c4243b", tension: 0.25, pointRadius: 2.5, borderWidth: 2, yAxisID: "y1" },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        plugins: { legend: { position: "bottom" }, tooltip: { mode: "index", intersect: false } },
        scales: {
          x: { title: { display: true, text: "Epoch" } },
          y: { position: "left", title: { display: true, text: "Train loss (MSE)" } },
          y1: { position: "right", title: { display: true, text: "Validation MAE" }, grid: { drawOnChartArea: false } },
        },
      },
    });
  },

  renderRun() {
    const run = this.ml.parent_run;
    const started = new Date(run.started_at);
    const when = started.toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" }) + " " +
      started.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", hour12: false });
    const commit = run.tags["mlflow.source.git.commit"];
    $("runMeta").innerHTML = [
      ["Run name", esc(run.name)],
      ["Run ID", `<span class="mono">${run.run_id}</span>`],
      ["Status", `<span class="pill ok">${esc(run.status)}</span>`],
      ["Started", when + " UTC"],
      ["Duration", run.duration_s.toFixed(1) + " s"],
      ["Source", esc(run.tags["mlflow.source.name"] || "torch_ml.py")],
      ["Git commit", commit ? `<span class="mono">${commit.slice(0, 8)}</span> on ${esc(run.tags["mlflow.source.git.branch"] || "main")}` : "–"],
    ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");

    const p = run.params;
    const params = [
      ["model", p.model], ["batch_size", p.batch_size], ["max_epochs", p.max_epochs],
      ["patience (early stopping)", p.patience], ["n_trials", p.n_trials], ["features", p.features],
      ["best_hidden_units", p.best_hidden_units], ["best_dropout", fmtNum(Number(p.best_dropout))],
      ["best_lr", fmtNum(Number(p.best_lr))], ["best_weight_decay", fmtNum(Number(p.best_weight_decay))],
    ];
    $("runParams").innerHTML = params.filter(([k, v]) => v != null)
      .map(([k, v]) => `<dt>${esc(k)}</dt><dd class="mono">${esc(String(v))}</dd>`).join("");

    const m = run.metrics;
    $("runMetrics").innerHTML = [
      ["test_mae", f3(m.test_mae) + " magnitude units of average miss"],
      ["test_rmse", f3(m.test_rmse)],
      ["test_r2", f3(m.test_r2) + " (1.0 = perfect)"],
      ["final_epochs (retraining)", TORCH_RES.final_epochs],
    ].map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join("");

    const lm = this.ml.logged_model;
    const items = [
      "<span class='mono'>charts/7_torch_predicted_vs_actual.png</span> - the chart below",
      "<span class='mono'>data/torch_results.json</span> - the metrics report",
    ];
    if (lm) {
      const sig = lm.signature || {};
      items.push(
        `<span class='mono'>final_model</span> (MLmodel) - flavor <b>pytorch</b> ${esc((lm.flavors.pytorch || {}).pytorch_version || "")}, ` +
        `python ${esc((lm.flavors.python_function || {}).python_version || "")}, size ${num.format(lm.size_bytes)} bytes, ` +
        `signature: input tensor float32 ${esc((sig.inputs || "").includes("16") ? "[-1, 16]" : "?")} &rarr; output float32 [-1]`,
      );
    } else {
      items.push("<span class='mono'>final_model</span> (MLmodel) - the PyTorch model, logged with an input example so the graph and signature are recorded");
    }
    $("runArtifacts").innerHTML = items.map((i) => `<li>${i}</li>`).join("");
  },

  renderCompare() {
    $("testCompareNote").innerHTML =
      `The forest wins on every score (MAE ${f3(SK_RESULTS.test_mae)} vs ${f3(TORCH_RES.test_mae)}, R&sup2; ${f3(SK_RESULTS.test_r2)} vs ${f3(TORCH_RES.test_r2)}). ` +
      `That is the honest result the two result files exist to show: with 16 features and ~8,500 rows, a gradient-boosted forest is hard to beat. ` +
      `The point of Project 3 is the training loop, the Optuna tuning and the MLflow tracking - and those all live on this page.`;
    makeChart("cTestCompare", testCompareConfig());
  },
};

// Start on the tab named in the URL hash (or the dashboard). This runs last
// so the predict/experiments objects above already exist when showTab needs
// them.
const openingTab = location.hash.replace("#", "");
showTab(TABS.includes(openingTab) ? openingTab : "dashboard");
