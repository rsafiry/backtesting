"use strict";
const get = (id) => document.getElementById(id);
const run = JSON.parse(get("data").textContent);
const n = run.dates.length,
  actual = run.equity[n - 1],
  hold = run.benchmark[n - 1];
const gap = actual - hold,
  gain = actual / run.start - 1;
const pretty = (x, digits = 2) =>
  x.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const signed = (x) => (x > 0 ? "+" : "") + pretty(x);
const pct = (x) => signed(100 * x) + "%";
const tone = (x) => (x > 0 ? "plus" : x < 0 ? "minus" : "");
const date = (s) =>
  new Date(s + "T00:00:00Z").toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
const state = { loss: false, points: false, sort: false, index: n - 1 };

document.title = get("title").textContent = run.symbol + "  /  " + run.strategy;
get("dates").innerHTML =
  date(run.dates[0]) +
  " – " +
  date(run.dates[n - 1]) +
  "<br><small>" +
  pretty(n, 0) +
  " sessions · " +
  pretty(run.start) +
  " starting cash</small>";
get("settings").textContent =
  "Allocation " +
  (100 * run.allocation).toLocaleString("en-US") +
  "%   ·   " +
  run.commission +
  " bps commission   ·   " +
  run.slippage +
  " bps slippage   ·   " +
  pretty(run.fills, 0) +
  " orders   ·   Close signals executed at the next open";
get("metrics").innerHTML = [
  ["Strategy", pretty(actual), pct(gain) + " return", "plus"],
  ["Buy &amp; hold", pretty(hold), pct(hold / run.start - 1) + " return", ""],
  ["Ending gap", signed(gap), signed((100 * gap) / run.start) + " percentage points", tone(gap)],
  [
    "Time invested",
    pretty((100 * run.invested) / n, 1) + "%",
    pretty(n - run.invested, 0) + " sessions in cash",
    "",
  ],
]
  .map(
    ([title, value, note, cls]) =>
      `<div><small>${title}</small><b class="${cls}">${value}</b><small>${note}</small></div>`,
  )
  .join("");

function comparison() {
  const fmt = (x) => (state.points ? signed((x * 100) / run.start) + " pp" : signed(x));
  const parts = run.attribution;
  const largest = Math.max(...Object.values(parts).map(Math.abs), Number.EPSILON);
  const labels = {
    cash_intraday: "Cash · intraday",
    cash_overnight: "Cash · overnight",
    unallocated: "Idle cash",
    relative_costs: "Trading costs",
  };
  get("parts").innerHTML =
    Object.entries(parts)
      .map(
        ([key, x]) =>
          `<div class="pair"><span>${labels[key]}</span><div><i style="width:${(100 * Math.abs(x)) / largest}%;background:var(--${x < 0 ? "loss" : "teal"})"></i></div><b class="${tone(x)}">${fmt(x)}</b></div>`,
      )
      .join("") + `<div class="pair total"><span>Ending gap</span><b>${fmt(gap)}</b></div>`;
  const periods = run.periods.slice();
  if (!periods.length) {
    get("periods").hidden = true;
    return;
  }
  if (state.sort) periods.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
  const headers = Array.from(document.querySelectorAll("#periods th"), (th) => th.textContent);
  get("rows").innerHTML = periods
    .map(
      (p) =>
        `<tr><td>${date(p.start)}</td><td>${date(p.end)} · ${p.end_price}</td><td>${p.sessions}</td><td>${pct(p.asset_return)}</td>` +
        [p.intraday, p.overnight, p.impact].map((x) => `<td class="${tone(x)}">${fmt(x)}</td>`).join("") +
        "</tr>",
    )
    .join("");
  for (const cell of get("rows").querySelectorAll("td")) cell.dataset.label = headers[cell.cellIndex];
}

function line(x1, y1, x2, y2, color = "var(--line)") {
  return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}"/>`;
}
function label(x, y, text, anchor = "middle") {
  return `<text x="${x}" y="${y}" text-anchor="${anchor}">${text}</text>`;
}
function historyChart() {
  const chart = get("path"),
    width = chart.clientWidth,
    height = chart.clientHeight;
  const a = state.loss ? run.drawdown : run.equity;
  const b = state.loss ? run.benchmark_drawdown : run.benchmark;
  let lo = state.loss ? 0 : run.start,
    hi = lo;
  for (let i = 0; i < n; i++) {
    lo = Math.min(lo, a[i], b[i]);
    hi = Math.max(hi, a[i], b[i]);
  }
  if (hi === lo) lo -= state.loss ? 0.01 : hi * 0.01;
  const step = (hi - lo) / 5;
  const scale = 10 ** Math.floor(Math.log10(step));
  const interval = ([1, 2, 2.5, 5].find((k) => k * scale >= step) || 10) * scale;
  const digits = Math.min(
    8,
    Math.max(0, Math.ceil(-Math.log10(interval)) + (Number.isInteger(interval) ? 0 : 1)),
  );
  const format = state.loss ? (x) => pretty(x * 100, Math.max(0, digits - 2)) + "%" : (x) => pretty(x, digits);
  lo = Math.floor(lo / interval) * interval;
  hi = Math.ceil(hi / interval) * interval;
  const left = 12 + 7.6 * Math.max(format(lo).length, format(hi).length),
    right = width - 8;
  const bottom = height - 25;
  const x = (i) => left + ((right - left) * (i + 0.5)) / n;
  const y = (value) => 9 + ((bottom - 9) * (hi - value)) / (hi - lo);
  const indexes = new Map(run.dates.map((d, i) => [d, i]));
  let svg = "";
  for (const p of run.periods) {
    const start = indexes.get(p.start);
    svg += `<rect x="${x(start - 0.5)}" y="9" width="${((right - left) * p.sessions) / n}" height="${bottom - 9}" fill="var(--gold)" opacity=".76"/>`;
  }
  for (let k = 0; k <= Math.round((hi - lo) / interval); k++) {
    const level = hi - interval * k;
    svg += line(left, y(level), right, y(level)) + label(left - 9, y(level) + 4, format(level), "end");
  }
  const ticks = Math.min(n, Math.max(2, Math.floor((right - left) / 140)));
  for (let i = 0; i < ticks; i++) {
    const j = ticks === 1 ? 0 : Math.round(((n - 1) * i) / (ticks - 1));
    svg += label(
      x(j),
      height - 3,
      n > 460 && i > 0 && i < ticks - 1 ? date(run.dates[j]).split(" ").slice(1).join(" ") : date(run.dates[j]),
      ticks === 1 ? "middle" : i === 0 ? "start" : i === ticks - 1 ? "end" : "middle",
    );
  }
  for (const [series, color] of [
    [b, "var(--blue)"],
    [a, "var(--teal)"],
  ]) {
    const points = series.map((v, i) => x(i).toFixed(2) + "," + y(v).toFixed(2)).join(" ");
    svg += `<polyline points="${points}" stroke="${color}" stroke-width="1.7" stroke-linejoin="round" fill="none"/>`;
  }
  chart.innerHTML = svg + '<g id="cursor"></g>';
  function inspect(index) {
    const i = (state.index = Math.min(n - 1, Math.max(0, index)));
    get("cursor").innerHTML =
      line(x(i), 9, x(i), bottom, "#879794") +
      [a, b]
        .map(
          (s, k) =>
            `<circle cx="${x(i)}" cy="${y(s[i])}" r="3.5" stroke="white" fill="var(--${k ? "blue" : "teal"})"/>`,
        )
        .join("");
    const fmt = state.loss ? pct : pretty;
    get("readout").textContent =
      date(run.dates[i]) + "    ·    Strategy " + fmt(a[i]) + "    ·    Buy & hold " + fmt(b[i]);
  }
  chart.onpointermove = chart.onpointerdown = (e) =>
    inspect(Math.floor((n * (e.clientX - chart.getBoundingClientRect().left - left)) / (right - left)));
  chart.onkeydown = (e) => {
    const keys = { ArrowLeft: state.index - 1, ArrowRight: state.index + 1, Home: 0, End: n - 1 };
    if (Object.hasOwn(keys, e.key)) {
      e.preventDefault();
      inspect(keys[e.key]);
    }
  };
  inspect(state.index);
}

function histogram() {
  const chart = get("histogram"),
    values = run.alternatives,
    count = values.length;
  if (!count) {
    chart.style.display = "none";
    get("ranking").textContent = "No distinct shift preserves this schedule’s starting and ending positions.";
    return;
  }
  const { below, ties, median } = run;
  get("ranking").innerHTML =
    `Strategy beat <b>${pretty(below, 0)} of ${pretty(count, 0)}</b> shifts` +
    (ties ? " (" + pretty(ties, 0) + " tied)" : "") +
    ". Median return " +
    pct(median) +
    ".";
  const w = chart.clientWidth;
  let lo = Math.min(values[0], gain),
    hi = Math.max(values[count - 1], gain);
  if (hi - lo < 1e-10) {
    chart.style.display = "none";
    return;
  }
  const bins = Array(42).fill(0);
  const fraction = (v) => (v - lo) / (hi - lo);
  for (const v of values) bins[Math.min(bins.length - 1, Math.floor(fraction(v) * bins.length))]++;
  const step = w / bins.length,
    peak = Math.max(...bins);
  const x = fraction(gain) * w;
  chart.innerHTML =
    bins
      .map((c, i) => {
        const h = (65 * c) / peak;
        return `<rect x="${i * step}" y="${94 - h}" width="${Math.max(1, step - 1.5)}" height="${h}" fill="#adbfda"><title>${pct(lo + (i * (hi - lo)) / bins.length)} to ${pct(lo + ((i + 1) * (hi - lo)) / bins.length)} · ${c} shifts</title></rect>`;
      })
      .join("") +
    line(x, 19, x, 94, "var(--teal)") +
    label(Math.max(62, Math.min(w - 62, x)), 13, "Actual " + pct(gain)) +
    label(0, 112, pct(lo), "start") +
    label(w, 112, pct(hi), "end");
}

function toggle(name, first, second, draw) {
  for (const id of [first, second])
    get(id).onclick = () => {
      state[name] = id === second;
      get(first).setAttribute("aria-pressed", String(!state[name]));
      get(second).setAttribute("aria-pressed", String(state[name]));
      draw();
    };
}
toggle("loss", "balance", "loss", historyChart);
toggle("points", "amount", "points", comparison);
get("sort").onclick = () => {
  state.sort = !state.sort;
  get("sort").setAttribute("aria-pressed", String(state.sort));
  comparison();
};
function renderCharts() {
  historyChart();
  histogram();
}
comparison();
renderCharts();
window.addEventListener("resize", renderCharts);
window.addEventListener("beforeprint", renderCharts);
window.addEventListener("afterprint", renderCharts);
