(function () {
"use strict";
// v2 intervention metadata as definition-list rows (kinds, site, scope, metrics, reference)
function interventionMeta(iv, esc) {
  iv = iv || {};
  const kinds = Object.entries(iv.kinds || {}).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  const metrics = Object.entries(iv.metrics || {}).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  const ref = iv.reference ? `<dt>mean over</dt><dd>${esc(iv.reference.prompts)} ${esc(iv.reference.source)}</dd>` : "";
  const n = (iv.list || []).length;
  return `<div><h3>Recorded interventions (${n})</h3><dl>${kinds}<dt>site</dt><dd>${esc(iv.site || "—")}</dd>` +
    `<dt>scope</dt><dd>${esc(iv.scope || "—")}</dd>${ref}${metrics}</dl></div>`;
}
const RUN = JSON.parse(document.getElementById("run-data").textContent);
// verdicts across all probe prompts, per metric (circuitreel.stats.replay_stats); null if rendered without
const STATS = JSON.parse((document.getElementById("stats-data") || { textContent: "null" }).textContent);
const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const STEPS = RUN.steps, HEADS = RUN.probe.heads, PROMPTS = RUN.prompts;
const OBS = {};
for (const o of RUN.observations) (OBS[o.step] = OBS[o.step] || {})[o.prompt] = o;
// rows: last layer on top (read-out end), heads in order
const ROWS = [...HEADS].sort((a, b) => b.layer - a.layer || a.head - b.head);

const KINDS = Object.keys((RUN.interventions && RUN.interventions.kinds) || { zero: 1 });
const HAS_LOGPROB = RUN.observations.some((o) => o.baseline && typeof o.baseline.logprob === "number");
const HAS_MARGIN = RUN.observations.some((o) => o.baseline && typeof o.baseline.margin === "number");
const state = { si: STEPS.length - 1, pid: PROMPTS[0].id, hid: HEADS[0].id, ablate: false, log: STEPS[STEPS.length - 1] >= 200,
                kind: KINDS.includes("mean") ? "mean" : KINDS[0], metric: HAS_MARGIN ? "margin" : HAS_LOGPROB ? "logprob" : "p" };
readHash();

// ------------------------------------------------------------ helpers
const tokenString = (run, id) => run.vocab ? run.vocab[id] : ((run.token_strings || {})[id] ?? String(id));
const isNum = (x) => typeof x === "number" && isFinite(x);
const fmtP = (x) => !isNum(x) ? "not recorded" : (x >= 0.001 || x === 0 ? x.toFixed(3) : x.toExponential(1));
const fmtD = (x) => !isNum(x) ? "—" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(3);
const fmtStep = (s) => s.toLocaleString("en-US");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const prompt = () => PROMPTS.find((p) => p.id === state.pid);
const head = () => HEADS.find((h) => h.id === state.hid);
const step = () => STEPS[state.si];
const obsAt = (s, pid) => (OBS[s] || {})[pid || state.pid] || null;
// metric: margin (target logit - best other logit; unbounded, keeps measuring confidence after P ~ 1),
// log P (spreads out small probabilities, but -> 0 as P -> 1), P (probability)
const METRICS = {
  p: { label: "P", fmt: (v) => fmtP(v), scale: 0.5, unit: "" },
  logprob: { label: "log P", fmt: (v) => (isNum(v) ? v.toFixed(3) : "not recorded"), scale: 2, unit: " nats" },
  margin: { label: "margin", fmt: (v) => (isNum(v) ? v.toFixed(2) : "not recorded"), scale: 4, unit: "" },
};
const KIND_TEXT = { zero: "zeroed", mean: "replaced by its mean", patch: "patched from the corrupted prompt", base: "set to its base-model output" };
const baseOf = (o, m = state.metric) => {
  if (!o || !o.baseline) return null;
  const v = m === "p" ? o.baseline.p_target : o.baseline[m];
  return isNum(v) ? v : null;
};
const effOf = (o, hid, m = state.metric, k = state.kind) => {
  const e = o && o.effects ? o.effects[`${k}/${hid}`] : null;
  if (!e) return null;
  // paired reference: when the effect names an untouched copy from its own forward pass (e.ref),
  // show baseline + (intervened − that copy), so batch-dependent rounding does not read as an effect
  const r = isNum(e.ref) && o.null ? o.null[e.ref] : null;
  const adj = (q) => (!isNum(e[q]) ? null : r && isNum(r[q]) && o.baseline && isNum(o.baseline[q]) ? o.baseline[q] + e[q] - r[q] : e[q]);
  const v = m === "p" ? (isNum(adj("logprob")) ? Math.min(1, Math.exp(adj("logprob"))) : null) : adj(m);
  return isNum(v) ? v : null;
};
const base = (o) => baseOf(o);
const abl = (o, hid) => effOf(o, hid);
const delta = (o, hid) => { const a = abl(o, hid), b = base(o); return isNum(a) && isNum(b) ? a - b : null; };
const fmtV = (v) => METRICS[state.metric].fmt(v);
// the selected effect across all probe prompts at step index si: [verdict, lo, hi, mean] or null
const VTXT = { detected: "detected", small: "small (below the minimum effect)", uncertain: "uncertain (the interval includes 0)",
               within_noise: "within the numerical floor" };
const acrossAt = (hid, si, k = state.kind) => {
  const S = STATS && STATS[state.metric];
  return S && S.steps[si] === STEPS[si] && S.cells[`${k}/${hid}`] ? S.cells[`${k}/${hid}`][si] : null;
};
const acrossText = (hid, si) => {
  const S = STATS && STATS[state.metric], r = acrossAt(hid, si);
  if (!S) return state.metric === "p" && STATS ? "verdicts are given in margin and log P, not P" : "";
  if (!r) return "";
  const few = S.n_prompts < S.min_prompts ? ` · fewer than ${S.min_prompts} prompts, so provisional` : "";
  return `across all ${S.n_prompts} prompts: mean Δ ${fmtD(r[3])}, 95% interval [${fmtD(r[1])}, ${fmtD(r[2])}], <b>${VTXT[r[0]] || r[0]}</b>${few}`;
};
const mlab = (p) => `${METRICS[state.metric].label}(${esc(p.target)})`;
const tok = (p, i) => `${esc(p.tokens[i])}<sub>${i}</sub>`;
const tq = (p) => `“${esc(p.target)}”`;
function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
const tip = $("tooltip");
function showTip(html, x, y) {
  tip.innerHTML = html; tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = Math.min(x + 14, innerWidth - r.width - 8) + "px";
  tip.style.top = Math.max(8, y - r.height - 10) + "px";
}
const hideTip = () => { tip.hidden = true; };
function nearestStepIndex(s) {
  let best = 0;
  for (let i = 1; i < STEPS.length; i++) if (Math.abs(STEPS[i] - s) < Math.abs(STEPS[best] - s)) best = i;
  return best;
}
// perceptually uniform ramp (viridis stops) for attention weight 0..1
const VIR = ["#440154", "#482878", "#3e4a89", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"];
function viridis(t) {
  t = Math.max(0, Math.min(1, t)) * (VIR.length - 1);
  const i = Math.min(VIR.length - 2, Math.floor(t)), f = t - i;
  const a = VIR[i], b = VIR[i + 1], ch = (h, k) => parseInt(h.slice(1 + 2 * k, 3 + 2 * k), 16);
  return "#" + [0, 1, 2].map((k) => Math.round(ch(a, k) + (ch(b, k) - ch(a, k)) * f).toString(16).padStart(2, "0")).join("");
}
const inkOn = (t) => (t > 0.62 ? "#1b1c20" : "#ffffff");

function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  if (h.has("p") && PROMPTS.some((p) => p.id === h.get("p"))) state.pid = h.get("p");
  if (h.has("h") && HEADS.some((x) => x.id === h.get("h"))) state.hid = h.get("h");
  if (h.has("s")) state.si = nearestStepIndex(+h.get("s"));
  if (h.has("ablate")) state.ablate = h.get("ablate") === "1";
  if (h.has("log")) state.log = h.get("log") === "1";
  if (h.has("k") && KINDS.includes(h.get("k"))) state.kind = h.get("k");
  if (h.has("m") && ["p", "logprob", "margin"].includes(h.get("m"))) state.metric = h.get("m");
}
const hashFor = () => `#p=${state.pid}&h=${state.hid}&s=${step()}&ablate=${state.ablate ? 1 : 0}&log=${state.log ? 1 : 0}&k=${state.kind}&m=${state.metric}`;
function set(patch) { Object.assign(state, patch); render(); }

// ------------------------------------------------------------ static
function renderStatic() {
  const r = RUN.run, m = RUN.metrics || {}, mc = r.model || {};
  document.title = `circuitreel · ${r.name || r.id}`;
  $("run-chip").textContent = `${r.name || r.id} · seed ${r.seed ?? "?"}`;
  $("run-chip").title = `run ${r.id} · ${mc.n_layers ?? "?"} layers × ${mc.n_heads ?? "?"} heads · ${STEPS.length} recorded steps × ${PROMPTS.length} prompts`;
  const ho = m.held_out && m.held_out.all;
  $("acc-chip").textContent = ho ? `held-out ${(100 * ho.accuracy).toFixed(1)}% · chance ${(100 * ho.chance_copy_random_context_label).toFixed(0)}%` : "no held-out metrics";
  $("acc-chip").title = ho ? `n=${ho.n} held-out sequences. Chance: ${(100 * ho.chance_uniform_label).toFixed(0)}% for a uniform label guess, ${(100 * ho.chance_copy_random_context_label).toFixed(1)}% for copying a random label from the context.` : "";

  const sel = $("prompt-select");
  PROMPTS.forEach((p) => {
    const o = document.createElement("option");
    o.value = p.id;
    o.textContent = `${p.tokens.join(" ")}   →  ${p.target}`;
    sel.appendChild(o);
  });
  sel.onchange = () => set({ pid: sel.value });

  const slider = $("step-slider");
  slider.max = STEPS.length - 1;
  slider.oninput = () => set({ si: +slider.value });
  $("slider-min").textContent = `step ${fmtStep(STEPS[0])}`;
  $("slider-max").textContent = `step ${fmtStep(STEPS[STEPS.length - 1])}`;
  const ticks = $("slider-ticks"), every = Math.max(1, Math.ceil(STEPS.length / 60));
  STEPS.forEach((s, i) => {
    if (i % every && i !== STEPS.length - 1) return;
    const t = document.createElement("div");
    t.className = "tk" + (i % (every * 10) === 0 || i === STEPS.length - 1 ? " major" : "");
    t.style.left = (STEPS.length > 1 ? (100 * i) / (STEPS.length - 1) : 0) + "%";
    t.title = `step ${fmtStep(s)}`;
    ticks.appendChild(t);
  });
  $("prev").onclick = () => set({ si: Math.max(0, state.si - 1) });
  $("next").onclick = () => set({ si: Math.min(STEPS.length - 1, state.si + 1) });
  $("ablate-toggle").onclick = () => set({ ablate: !state.ablate });
  $("log-toggle").onclick = () => set({ log: !state.log });
  document.querySelectorAll("[data-metric]").forEach((b) => { b.onclick = () => set({ metric: b.dataset.metric }); });
  document.querySelectorAll("[data-kind]").forEach((b) => {
    if (!KINDS.includes(b.dataset.kind)) b.hidden = true;
    b.onclick = () => set({ kind: b.dataset.kind });
  });
  $("play-btn").onclick = togglePlay;
  $("permalink-btn").onclick = async () => {
    const url = location.href.split("#")[0] + hashFor();
    try { await navigator.clipboard.writeText(url); $("permalink-btn").textContent = "✓ copied"; }
    catch (e) { window.prompt("Copy this link:", url); }
    setTimeout(() => { $("permalink-btn").textContent = "🔗 permalink"; }, 1500);
  };
  document.addEventListener("keydown", (e) => {
    if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    if (e.key === "ArrowLeft") set({ si: Math.max(0, state.si - 1) });
    else if (e.key === "ArrowRight") set({ si: Math.min(STEPS.length - 1, state.si + 1) });
    else if (e.key === " " && e.target.tagName !== "BUTTON") { e.preventDefault(); togglePlay(); }
  });
  renderMeta();
}

let timer = null;
function togglePlay() {
  const btn = $("play-btn");
  if (timer) { clearInterval(timer); timer = null; btn.setAttribute("aria-pressed", "false"); btn.textContent = "▶"; return; }
  if (state.si === STEPS.length - 1) set({ si: 0 });
  btn.setAttribute("aria-pressed", "true"); btn.textContent = "❚❚";
  timer = setInterval(() => {
    if (state.si >= STEPS.length - 1) return togglePlay();
    set({ si: state.si + 1 });
  }, Math.max(40, Math.min(200, 9000 / STEPS.length)));
}

function renderMeta() {
  const r = RUN.run, m = RUN.metrics || {}, iv = RUN.interventions, pr = RUN.probe, hw = m.hardware || {};
  let ho = "—";
  if (m.held_out) {
    ho = `<table class="data"><tr><th>split</th><th>n</th><th>accuracy</th><th>chance: uniform</th><th>chance: random context label</th></tr>` +
      Object.entries(m.held_out).map(([k, v]) => `<tr><td>${esc(k.replace("_", " "))}</td><td>${v.n}</td><td>${(100 * v.accuracy).toFixed(1)}%</td>` +
        `<td>${(100 * v.chance_uniform_label).toFixed(1)}%</td><td>${(100 * v.chance_copy_random_context_label).toFixed(1)}%</td></tr>`).join("") + `</table>`;
  }
  $("meta").innerHTML = `
    <div><h3>Held-out evaluation (separate from the probe prompts)</h3>${ho}</div>
    <div><h3>Run</h3><dl>
      <dt>id</dt><dd class="mono">${esc(r.id)}</dd><dt>seed</dt><dd>${esc(r.seed ?? "—")}</dd>
      <dt>task</dt><dd>${esc(r.task || "—")}</dd><dt>created</dt><dd>${esc(r.created_utc || "—")}</dd>
      <dt>training time</dt><dd>${isNum(m.train_seconds) ? `${m.train_seconds.toFixed(1)} s measured (${esc(hw.processor || "")}, ${esc(hw.device || r.device || "")}, ${esc(hw.torch_threads ?? "?")} thread)` : "—"}</dd>
      <dt>format</dt><dd class="mono">${esc(RUN.format)} v${RUN.version}</dd></dl></div>
    ${interventionMeta(iv, esc)}
    <div><h3>Probe</h3><dl>
      <dt>interval</dt><dd>every ${pr.interval} optimiser steps</dd><dt>step</dt><dd>${esc(pr.step_semantics)}</dd>
      <dt>mode</dt><dd>${esc(pr.mode)}</dd><dt>attention</dt><dd>${esc(pr.attention_definition)}</dd></dl></div>`;
}

// ------------------------------------------------------------ header + controls
function renderControls() {
  const p = prompt();
  $("step-chip").textContent = `step ${fmtStep(step())}`;
  $("step-label").textContent = `step ${fmtStep(step())} · sample ${state.si + 1}/${STEPS.length}`;
  $("step-slider").value = state.si;
  $("step-slider").setAttribute("aria-valuetext", `optimiser step ${step()}`);
  $("prompt-select").value = state.pid;
  $("prompt-info").innerHTML = `expected next token <b class="mono">${esc(p.target)}</b> (id ${p.target_id}) · query = final ${tok(p, p.query_position)} · ` +
    `recorded at ${STEPS.length} steps, no inference in the browser`;
  const at = $("ablate-toggle");
  at.setAttribute("aria-pressed", state.ablate);
  at.textContent = `⊘ ablate ${state.hid}`;
  at.title = `Overlay the recorded value with ${state.hid}'s output ${KIND_TEXT[state.kind]} before the output projection`;
  document.querySelectorAll("[data-metric]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.metric === state.metric));
  document.querySelectorAll("[data-kind]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.kind === state.kind));
  $("log-toggle").setAttribute("aria-pressed", state.log);
}

// ------------------------------------------------------------ attention grid
function renderGrid() {
  const p = prompt(), o = obsAt(step()), q = p.query_position;
  $("grid-hint").innerHTML = `cell = attention from the final ${tok(p, q)} to each token · last column = Δ ${mlab(p)} when that head is ${KIND_TEXT[state.kind]} · click a row to pin`;
  const answerPos = p.token_ids.findIndex((t, i) => i < q && t === p.target_id);
  const role = (i) => (i === q ? "query" : p.token_ids[i] === p.token_ids[q] ? "same key" : i === answerPos ? "answer" : "");
  let html = `<thead><tr><th></th>${p.tokens.map((t, i) => `<th class="tokhead${i === q ? " query" : ""}">${tok(p, i)}</th>`).join("")}<th class="colsep"></th><th class="tokhead">Δ P(${esc(p.target)})</th></tr>` +
    `<tr><th></th>${p.tokens.map((t, i) => `<th class="rolehead">${role(i)}</th>`).join("")}<th></th><th class="rolehead">if disabled</th></tr></thead><tbody>`;
  let prevLayer = null;
  // large models: one layer of the grid at a time (the pinned head's layer)
  const PAGED = HEADS.length > 16;
  const chips = $("layer-chips");
  chips.hidden = !PAGED;
  if (PAGED) {
    const layers = [...new Set(HEADS.map((x) => x.layer))].sort((a, b) => a - b);
    chips.innerHTML = `layer ` + layers.map((l) => `<button class="btn" data-layer="${l}" aria-pressed="${l === head().layer}">${l}</button>`).join("") +
      `<span>· ${HEADS.filter((x) => x.layer === head().layer).length} of ${HEADS.length} heads shown</span>`;
    chips.querySelectorAll("button").forEach((b) => {
      b.onclick = () => { const l = +b.dataset.layer; if (l !== head().layer) set({ hid: HEADS.filter((x) => x.layer === l).sort((a, c) => a.head - c.head)[0].id }); };
    });
  }
  for (const h of (PAGED ? ROWS.filter((x) => x.layer === head().layer) : ROWS)) {
    const att = o && o.attention && o.attention[h.id];
    const pinned = h.id === state.hid;
    html += `<tr class="${pinned ? "pinned" : ""}${prevLayer !== null && prevLayer !== h.layer ? " layer-sep" : ""}" data-hid="${h.id}">` +
      `<th><button class="rowhead" data-testid="head-${h.id}" aria-pressed="${pinned}">L${h.layer} H${h.head}</button></th>`;
    prevLayer = h.layer;
    for (let i = 0; i <= q; i++) {
      const w = att && att.weights ? att.weights[i] : null;
      const style = isNum(w) ? `background:${viridis(w)};color:${inkOn(w)}` : "";
      html += `<td class="cell att${pinned ? " tokcol" : ""}" style="${style}" data-pos="${i}"${pinned ? ` data-testid="attn-w-${i}"` : ""}>${isNum(w) ? w.toFixed(3) : "—"}</td>`;
    }
    const d = delta(o, h.id);
    const pct = d === null ? 0 : Math.round(Math.min(1, Math.abs(d) / METRICS[state.metric].scale) * 75);
    const bg = `color-mix(in srgb, ${d !== null && d < 0 ? "var(--neg)" : "var(--pos)"} ${pct}%, var(--mid))`;
    html += `<td class="colsep"></td><td class="cell dcell" style="background:${bg}" data-delta="1">${fmtD(d)}</td></tr>`;
  }
  const g = $("attn-grid");
  g.innerHTML = html + "</tbody>";
  g.querySelectorAll("tbody tr").forEach((tr) => {
    const hid = tr.dataset.hid;
    tr.onclick = () => set({ hid });
    tr.querySelectorAll("td.att").forEach((td) => {
      const i = +td.dataset.pos;
      td.onpointermove = (ev) => {
        const w = o && o.attention && o.attention[hid] ? o.attention[hid].weights[i] : null;
        showTip(`<b>${hid}</b> · step ${fmtStep(step())}<br>final ${esc(p.tokens[q])}<sub>${q}</sub> → ${esc(p.tokens[i])}<sub>${i}</sub>: ${isNum(w) ? w.toFixed(4) : "not recorded"}`, ev.clientX, ev.clientY);
      };
      td.onpointerleave = hideTip;
    });
    const dc = tr.querySelector("td[data-delta]");
    dc.onpointermove = (ev) => { const t = acrossText(hid, state.si);
      showTip(`<b>${hid}</b> ${KIND_TEXT[state.kind]} at step ${fmtStep(step())}<br>${mlab(p)} ${fmtV(abl(o, hid))} vs baseline ${fmtV(base(o))}${t ? "<br>" + t : ""}`, ev.clientX, ev.clientY); };
    dc.onpointerleave = hideTip;
  });
  const ramp = `linear-gradient(90deg, ${[0, .25, .5, .75, 1].map(viridis).join(",")})`;
  $("grid-legend").innerHTML = `<span style="white-space:nowrap">attention weight 0 <span class="ramp" style="background:${ramp}"></span> 1</span>` +
    `<span>rows sum to 1 over keys 0–${q} (causal) · “same key” = earlier copy of the queried token, “answer” = position holding ${tq(p)}</span>`;
}

// ------------------------------------------------------------ trajectory
const TL = { w: 600, h: 300, ml: 44, mr: 14, mt: 10, mb: 40 };
function renderTimeline() {
  const p = prompt(), hid = state.hid;
  $("traj-subtitle").innerHTML = `${METRICS[state.metric].label}(${tq(p)}) at the final ${tok(p, p.query_position)}`;
  const box = $("timeline"); box.innerHTML = "";
  const svg = el("svg", { viewBox: `0 0 ${TL.w} ${TL.h}`, role: "img", "aria-label": `P(${p.target}) by optimiser step` }, box);
  const x0 = STEPS[0], x1 = Math.max(STEPS[STEPS.length - 1], x0 + 1);
  const tx = state.log ? (s) => Math.log10(1 + s) : (s) => s;
  const X = (s) => TL.ml + (tx(s) - tx(x0)) / (tx(x1) - tx(x0)) * (TL.w - TL.ml - TL.mr);
  // y range: P is 0..1; log P and margin use the range of the plotted series
  let y0 = 0, y1 = 1;
  if (state.metric !== "p") {
    const vals = STEPS.flatMap((s) => [base(obsAt(s)), state.ablate ? abl(obsAt(s), hid) : null]).filter(isNum);
    y0 = Math.min(...vals, 0); y1 = Math.max(...vals, state.metric === "logprob" ? 0 : -Infinity);
    if (!(y1 > y0)) { y0 -= 1; y1 += 1; }
    const pad = 0.04 * (y1 - y0); y0 -= pad; if (state.metric !== "logprob") y1 += pad;
  }
  const Y = (v) => TL.mt + (1 - (v - y0) / (y1 - y0)) * (TL.h - TL.mt - TL.mb);
  const ax = el("g", { class: "axis" }, svg);
  for (const f of [0, 0.25, 0.5, 0.75, 1]) {
    const v = y0 + f * (y1 - y0);
    el("line", { x1: TL.ml, x2: TL.w - TL.mr, y1: Y(v), y2: Y(v), class: "gridline" }, ax);
    el("text", { x: TL.ml - 6, y: Y(v) + 4, "text-anchor": "end" }, ax).textContent = Math.abs(y1 - y0) >= 10 ? v.toFixed(0) : v.toFixed(2);
  }
  let xt = [];
  if (state.log) { xt = [0]; for (let t = 10; t <= x1; t *= 10) xt.push(t); }
  else {
    const raw = (x1 - x0) / 5, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const ts = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((t) => t >= raw);
    for (let t = Math.ceil(x0 / ts) * ts; t <= x1; t += ts) xt.push(t);
  }
  const lab = (t) => (t >= 1000 && t % 1000 === 0 ? t / 1000 + "k" : String(t));
  for (const t of xt) {
    if (t < x0) continue;
    el("line", { x1: X(t), x2: X(t), y1: TL.mt, y2: TL.h - TL.mb, class: "gridline" }, ax);
    el("text", { x: X(t), y: TL.h - TL.mb + 15, "text-anchor": "middle" }, ax).textContent = lab(t);
  }
  el("text", { x: (TL.ml + TL.w - TL.mr) / 2, y: TL.h - 6, "text-anchor": "middle" }, ax).textContent = `optimiser step${state.log ? " (log scale)" : ""}`;

  const series = [{ key: "baseline", color: "var(--baseline)", get: (s) => base(obsAt(s)) }];
  if (state.ablate) series.push({ key: "ablated", color: "var(--ablated)", get: (s) => abl(obsAt(s), hid) });
  const cs = step();
  el("line", { x1: X(cs), x2: X(cs), y1: TL.mt, y2: TL.h - TL.mb, stroke: "var(--text-dim)", "stroke-width": 1.2, "stroke-dasharray": "4 3" }, svg);
  const dotR = STEPS.length > 120 ? 1.6 : 2.4;
  for (const sr of series) {
    let d = "", pen = false;
    const g = el("g", {}, svg);
    for (const s of STEPS) {
      const v = sr.get(s);
      if (v === null) { pen = false; continue; }      // missing: break the line
      d += (pen ? "L" : "M") + X(s).toFixed(1) + " " + Y(v).toFixed(1); pen = true;
      el("circle", { cx: X(s), cy: Y(v), r: dotR, fill: sr.color }, g);
    }
    el("path", { d, fill: "none", stroke: sr.color, "stroke-width": 2, "stroke-linejoin": "round", "data-series": sr.key }, svg);
  }
  for (const sr of series) {
    const v = sr.get(cs);
    if (v !== null) el("circle", { cx: X(cs), cy: Y(v), r: 5, fill: sr.color, stroke: "var(--panel)", "stroke-width": 2 }, svg);
  }
  const hit = el("rect", { x: TL.ml, y: TL.mt, width: TL.w - TL.ml - TL.mr, height: TL.h - TL.mt - TL.mb, fill: "transparent", style: "cursor:crosshair" }, svg);
  const hover = el("line", { y1: TL.mt, y2: TL.h - TL.mb, stroke: "var(--text-dim)", "stroke-width": 1, visibility: "hidden", "pointer-events": "none" }, svg);
  const toStep = (ev) => {
    const r = svg.getBoundingClientRect(), sx = (ev.clientX - r.left) / r.width * TL.w;
    const u = tx(x0) + (sx - TL.ml) / (TL.w - TL.ml - TL.mr) * (tx(x1) - tx(x0));
    return nearestStepIndex(state.log ? Math.pow(10, u) - 1 : u);
  };
  hit.addEventListener("click", (ev) => set({ si: toStep(ev) }));
  hit.addEventListener("pointermove", (ev) => {
    const s = STEPS[toStep(ev)], o = obsAt(s);
    hover.setAttribute("x1", X(s)); hover.setAttribute("x2", X(s)); hover.setAttribute("visibility", "visible");
    showTip(`<b>step ${fmtStep(s)}</b><br>baseline ${mlab(p)} = ${fmtV(base(o))}` +
      (state.ablate ? `<br>${hid} ${KIND_TEXT[state.kind]} = ${fmtV(abl(o, hid))}` : ""), ev.clientX, ev.clientY);
  });
  hit.addEventListener("pointerleave", () => { hover.setAttribute("visibility", "hidden"); hideTip(); });
  $("timeline-legend").innerHTML = `<span><span class="sw" style="background:var(--baseline)"></span>baseline (all heads active)</span>` +
    (state.ablate ? `<span><span class="sw" style="background:var(--ablated)"></span>recorded intervention: ${esc(hid)} output ${KIND_TEXT[state.kind]} before W<sub>O</sub></span>`
      : `<span>press <b>⊘ ablate ${esc(hid)}</b> to overlay the counterfactual</span>`);
}

// ------------------------------------------------------------ comparison (race bars)
function renderComparison() {
  const p = prompt(), h = head(), o = obsAt(step()), b = base(o), a = abl(o, h.id);
  $("cmp-title").innerHTML = `${mlab(p)} at step ${fmtStep(step())} — baseline vs ${h.id} ${KIND_TEXT[state.kind]} <span class="badge-sm">recorded intervention</span>` +
    (state.metric !== "p" ? ` <span class="hint">bar length = probability</span>` : "");
  // bars always show the probability; the number shows the selected metric
  const bar = (cls, lab, v, pv, tid) => `<div class="bar ${cls}"><div class="fill" style="width:${isNum(pv) ? Math.max(0.5, pv * 100).toFixed(2) : 0}%"></div>` +
    `<span class="lab">${lab}</span><span class="num" data-testid="${tid}">${fmtV(v)}</span></div>`;
  const pred = o && o.baseline ? tokenString(RUN, o.baseline.top_id) : null;
  $("cmp").innerHTML = bar("base", "baseline", b, baseOf(o, "p"), "p-baseline") +
    bar("abl", `L${h.layer} H${h.head} ${({ zero: "zeroed", mean: "mean-ablated", patch: "patched from the corrupted prompt", base: "set to its base-model output" })[state.kind] || state.kind}`, a, effOf(o, h.id, "p"), "p-ablated") +
    `<div class="delta">Δ ${mlab(p)} = <b data-testid="p-delta">${isNum(a) && isNum(b) ? fmtD(a - b) : "—"}</b>` +
    (pred !== null && pred !== undefined ? ` · baseline top-1: <b class="mono">${esc(pred)}</b> (${fmtP(o.baseline.p_top)})` : "") + `</div>` +
    (acrossText(h.id, state.si) ? `<div class="hint" data-testid="across-prompts">This prompt only. ${h.id} ${acrossText(h.id, state.si)}. One run: other seeds can differ.</div>` : "");
}

// ------------------------------------------------------------ recorded moments (computed from the record)
function renderMoments() {
  const p = prompt(), cards = [];
  const first = STEPS.find((s) => (baseOf(obsAt(s), "p") ?? 0) >= 0.5);
  if (first !== undefined) cards.push({ kicker: "acquisition", title: `When does it learn ${tq(p)}?`,
    body: `Baseline P(${esc(p.target)}) first reaches ≥ 0.5 at step ${fmtStep(first)} (${fmtP(baseOf(obsAt(first), "p"))}); it was ${fmtP(baseOf(obsAt(STEPS[0]), "p"))} at step ${STEPS[0]}.`,
    go: { si: STEPS.indexOf(first) } });
  let worst = null, best = null;
  for (const s of STEPS) for (const h of HEADS) {
    const d = delta(obsAt(s), h.id);
    if (d === null) continue;
    if (!worst || d < worst.d) worst = { s, h: h.id, d };
    if (!best || d > best.d) best = { s, h: h.id, d };
  }
  if (worst) cards.push({ kicker: `largest single-head drop · ${state.kind} ablation`, title: `Ablating ${worst.h} at step ${fmtStep(worst.s)}`,
    body: `${mlab(p)} fell from ${fmtV(base(obsAt(worst.s)))} to ${fmtV(abl(obsAt(worst.s), worst.h))} (Δ ${fmtD(worst.d)}) for this prompt.`,
    go: { si: STEPS.indexOf(worst.s), hid: worst.h, ablate: true } });
  if (best && best.d > 0.02 * METRICS[state.metric].scale / 0.5) cards.push({ kicker: `a head that got in the way · ${state.kind} ablation`, title: `Ablating ${best.h} at step ${fmtStep(best.s)}`,
    body: `${mlab(p)} rose from ${fmtV(base(obsAt(best.s)))} to ${fmtV(abl(obsAt(best.s), best.h))} (Δ ${fmtD(best.d)}).`,
    go: { si: STEPS.indexOf(best.s), hid: best.h, ablate: true } });
  const last = STEPS[STEPS.length - 1];
  const fin = HEADS.map((h) => ({ h: h.id, d: delta(obsAt(last), h.id) })).filter((x) => x.d !== null).sort((a, b) => Math.abs(b.d) - Math.abs(a.d));
  if (fin.length) cards.push({ kicker: "end of training", title: `Step ${fmtStep(last)}: how much does any one head matter?`,
    body: `The largest single-head effect on this prompt is ${fin[0].h} (Δ ${mlab(p)} ${fmtD(fin[0].d)})${acrossText(fin[0].h, STEPS.length - 1) ? `; ${acrossText(fin[0].h, STEPS.length - 1)}` : ""}. Small single-head effects can mean several heads share the work; the monitoring dashboard's group panel tests that with joint ablations.`,
    go: { si: STEPS.length - 1, hid: fin[0].h, ablate: true } });
  const box = $("moments"); box.innerHTML = "";
  for (const c of cards) {
    const b = document.createElement("button");
    b.className = "card";
    b.innerHTML = `<div class="kicker">${c.kicker}</div><div class="title">${c.title}</div><div class="body">${c.body}</div>`;
    b.onclick = () => set(c.go);
    box.appendChild(b);
  }
}

function renderTable() {
  const p = prompt(), hid = state.hid;
  $("table").innerHTML = `<table class="data"><tr><th>optimiser step</th><th>baseline ${mlab(p)}</th><th>${esc(hid)} ${KIND_TEXT[state.kind]}</th><th>Δ</th><th>train loss</th></tr>` +
    STEPS.map((s, i) => {
      const o = obsAt(s), l = (RUN.train_loss || []).find((x) => x.step === s);
      return `<tr class="${i === state.si ? "cur" : ""}"><td>${s}</td><td>${fmtV(base(o))}</td><td>${fmtV(abl(o, hid))}</td><td>${fmtD(delta(o, hid))}</td><td>${l && isNum(l.loss) ? l.loss.toFixed(4) : "—"}</td></tr>`;
    }).join("") + `</table>`;
}

let lastPid = null;
function render() {
  renderControls(); renderGrid(); renderTimeline(); renderComparison(); renderTable();
  const mkey = `${state.pid}|${state.kind}|${state.metric}`;
  if (lastPid !== mkey) { renderMoments(); lastPid = mkey; }
  history.replaceState(null, "", hashFor());
}
renderStatic();
render();
window.__circuitreel = { run: RUN, state, set };
})();
