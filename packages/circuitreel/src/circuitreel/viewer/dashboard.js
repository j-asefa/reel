(function () {
"use strict";
// v2 intervention metadata as definition-list rows (kinds, site, scope, metrics, reference)
function interventionMeta(iv, esc) {
  iv = iv || {};
  const kinds = Object.entries(iv.kinds || {}).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  const metrics = Object.entries(iv.metrics || {}).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  const ref = iv.reference ? `<dt>mean over</dt><dd>${esc(iv.reference.prompts)} ${esc(iv.reference.source)}</dd>` : "";
  const n = (iv.list || []).length;
  if (!n) return `<div><h3>Probe answers only</h3><p>No interventions were recorded.</p></div>`;
  return `<div><h3>Recorded interventions (${n})</h3><dl>${kinds}<dt>site</dt><dd>${esc(iv.site || "—")}</dd>` +
    `<dt>scope</dt><dd>${esc(iv.scope || "—")}</dd>${ref}${metrics}</dl></div>`;
}
// Read-only training monitor. No controls: everything is shown at once.
// Embedded data renders offline; when served live (data-live="1") it re-reads run.json.
const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const LIVE = document.body.dataset.live === "1";
let RUN = JSON.parse($("run-data").textContent);
// verdicts per intervention cell (circuitreel.stats.dashboard_stats), computed in Python at export or by
// `circuitreel serve` (/stats.json); null in pages rendered without them
let STATS = JSON.parse(($("stats-data") || { textContent: "null" }).textContent);

const tokenString = (run, id) => run.vocab ? run.vocab[id] : ((run.token_strings || {})[id] ?? String(id));
const isNum = (x) => typeof x === "number" && isFinite(x);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmtStep = (s) => Number(s).toLocaleString("en-US");
const fmtP = (x) => !isNum(x) ? "—" : (x >= 0.001 || x === 0 ? x.toFixed(3) : x.toExponential(1));
const fmtD = (x) => !isNum(x) ? "—" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(3);
const pct = (x) => !isNum(x) ? "—" : (100 * x).toFixed(1) + "%";
const mean = (xs) => { const v = xs.filter(isNum); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
const tok = (p, i) => `${esc(p.tokens[i])}<sub>${i}</sub>`;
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
function hover(node, html) { node.addEventListener("pointermove", (e) => showTip(html(), e.clientX, e.clientY)); node.addEventListener("pointerleave", hideTip); }
const VIR = ["#440154", "#482878", "#3e4a89", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"];
function viridis(t) {
  t = Math.max(0, Math.min(1, t)) * (VIR.length - 1);
  const i = Math.min(VIR.length - 2, Math.floor(t)), f = t - i, ch = (h, k) => parseInt(h.slice(1 + 2 * k, 3 + 2 * k), 16);
  return "#" + [0, 1, 2].map((k) => Math.round(ch(VIR[i], k) + (ch(VIR[i + 1], k) - ch(VIR[i], k)) * f).toString(16).padStart(2, "0")).join("");
}
const diverging = (d, ext) => d === null ? "var(--mid)" :
  `color-mix(in srgb, ${d < 0 ? "var(--neg)" : "var(--pos)"} ${Math.round(Math.min(1, Math.abs(d) / ext) * 100)}%, var(--mid))`;

// ------------------------------------------------------------ derived series
function derive(run) {
  const steps = run.steps, heads = run.probe.heads, prompts = run.prompts;
  const obs = {};
  for (const o of run.observations) (obs[o.step] = obs[o.step] || {})[o.prompt] = o;
  const at = (s, pid) => (obs[s] || {})[pid] || null;
  const base = (o) => (o && o.baseline && isNum(o.baseline.p_target) ? o.baseline.p_target : null);
  const scal = {};
  for (const r of run.scalars || []) scal[r.step] = r;
  for (const r of run.train_loss || []) if (isNum(r.loss)) (scal[r.step] = scal[r.step] || { step: r.step }).train_loss = scal[r.step].train_loss ?? r.loss;
  const keys = [...new Set((run.scalars || []).flatMap((r) => Object.keys(r)).filter((k) => k !== "step"))];
  if (!keys.includes("train_loss") && Object.values(scal).some((r) => isNum(r.train_loss))) keys.push("train_loss");
  const meanP = steps.map((s) => mean(prompts.map((p) => base(at(s, p.id)))));
  const correct = steps.map((s) => prompts.filter((p) => { const o = at(s, p.id); return o && o.baseline && (typeof o.baseline.correct === "boolean" ? o.baseline.correct : o.baseline.top_id === p.target_id); }).length);
  // causal metric: the logit margin (target logit - best other logit) when recorded. Unlike P and
  // log P it keeps moving as the model grows confident (log P -> 0 as P -> 1). v1 runs: log P.
  const metric = run.observations.some((o) => o.baseline && isNum(o.baseline.margin)) ? "margin" : "logprob";
  const ivs = (run.interventions && run.interventions.list) || [];
  const kinds = Object.keys((run.interventions && run.interventions.kinds) || {});
  const delta = (iid, m = metric) => steps.map((s) => mean(prompts.map((p) => {
    const o = at(s, p.id), e = o && o.effects ? o.effects[iid] : null;
    // reference: the untouched copy of this prompt in the same forward pass when recorded (e.ref), else the baseline pass
    const r = e && isNum(e.ref) && o.null ? o.null[e.ref] : null, b = r ? r[m] : (o && o.baseline ? o.baseline[m] : null);
    return e && isNum(e[m]) && isNum(b) ? e[m] - b : null;
  })));
  const has = (iid) => ivs.some((d) => d.id === iid);
  // prompt groups: the label prefix before the first ":" (as in circuitreel.stats); one group = no split
  const groupOf = (p) => (p.label && p.label.includes(":") ? p.label.split(":", 1)[0] : "all");
  const promptGroups = {};
  for (const p of prompts) (promptGroups[groupOf(p)] = promptGroups[groupOf(p)] || []).push(p);
  const deltaIn = (iid, ps, m = metric) => steps.map((s) => mean(ps.map((p) => {
    const o = at(s, p.id), e = o && o.effects ? o.effects[iid] : null;
    const r = e && isNum(e.ref) && o.null ? o.null[e.ref] : null, b = r ? r[m] : (o && o.baseline ? o.baseline[m] : null);
    return e && isNum(e[m]) && isNum(b) ? e[m] - b : null;
  })));
  const importance = {};               // importance[kind][headId] -> series of Δ metric
  for (const k of kinds) { importance[k] = {}; for (const h of heads) if (has(`${k}/${h.id}`)) importance[k][h.id] = delta(`${k}/${h.id}`); }
  const mlps = ivs.filter((d) => d.target === "mlp");
  const mlpEffects = {};               // [kind]["mlp_L3"] -> series; a layer's whole MLP as one component
  for (const k of kinds) { mlpEffects[k] = {}; for (const d of mlps.filter((x) => x.kind === k)) mlpEffects[k][d.id.split("/")[1]] = delta(d.id); }
  const layers = ivs.filter((d) => d.target === "layer");
  const layerEffects = {};
  for (const k of kinds) { layerEffects[k] = {}; for (const d of layers.filter((x) => x.kind === k)) layerEffects[k][d.id.split("/")[1]] = delta(d.id); }
  const groupDefs = ivs.filter((d) => d.target === "answer_top" || d.target === "random");
  const members = {}; for (const r of run.group_members || []) members[r.step] = r.members;
  const groups = {};                   // groups[kind] = {top, random, sumOfParts, k}
  for (const k of kinds) {
    const top = groupDefs.find((d) => d.kind === k && d.target === "answer_top"), rnd = groupDefs.find((d) => d.kind === k && d.target === "random");
    if (!top) continue;
    const topName = top.id.split("/")[1];
    const sumParts = steps.map((s, i) => {
      const ms = (members[s] || {})[topName];
      if (!ms) return null;
      const parts = ms.map((hid) => (importance[k][hid] || [])[i]);
      return parts.every(isNum) ? parts.reduce((a, b) => a + b, 0) : null;
    });
    groups[k] = { k: top.k, topName, top: delta(top.id), random: rnd ? delta(rnd.id) : null, sumParts };
  }
  // direct logit attribution (optional): the change in margin through the direct path alone if the
  // head were replaced, i.e. minus its recorded contribution, so the sign matches the ablation panels
  const directLoss = {}, gap = {};     // [kind][headId] -> series; gap = measured Δ − direct Δ
  for (const k of kinds) {
    directLoss[k] = {}; gap[k] = {};
    for (const h of heads) {
      const ser = steps.map((s) => mean(prompts.map((p) => {
        const o = at(s, p.id), d = o && o.direct ? o.direct[h.id] : null;
        return d && isNum(d[k]) ? -d[k] : null;
      })));
      if (!ser.some(isNum)) continue;
      directLoss[k][h.id] = ser;
      const tot = importance[k][h.id] ? delta(`${k}/${h.id}`, "margin") : null;
      if (tot) gap[k][h.id] = ser.map((v, i) => (isNum(v) && isNum(tot[i]) ? tot[i] - v : null));
    }
  }
  // numerical floor per step (when null references were recorded): repeat = two untouched copies in one
  // pass; offset = an untouched copy in an intervention pass vs the separate baseline pass (largest over prompts)
  const noiseOf = (key) => steps.map((s) => { const v = prompts.map((p) => { const o = at(s, p.id); return o && o.noise ? o.noise[key] : null; }).filter(isNum); return v.length ? Math.max(...v) : null; });
  const floor = { repeat: noiseOf(metric + "_repeat"), offset: noiseOf(metric + "_offset") };
  const meanMargin = steps.map((s) => mean(prompts.map((p) => { const o = at(s, p.id); return o && o.baseline ? o.baseline.margin : null; })));
  const meanLogP = steps.map((s) => mean(prompts.map((p) => { const o = at(s, p.id); return o && o.baseline ? o.baseline.logprob : null; })));
  const answerAttn = {};
  for (const h of heads) {
    answerAttn[h.id] = steps.map((s) => mean(prompts.map((p) => {
      const o = at(s, p.id), att = o && o.attention && o.attention[h.id];
      const pos = p.token_ids.map((t, i) => (i < p.query_position && t === p.target_id ? i : -1)).filter((i) => i >= 0);
      if (!att || !att.weights || !pos.length) return null;
      return pos.reduce((acc, i) => acc + (isNum(att.weights[i]) ? att.weights[i] : 0), 0);
    })));
  }
  // attention statistics over every query position (optional; older records and the Unsloth
  // adapter have none): the largest pre-softmax logit (max over prompts) and the mean row entropy
  const maxLogit = {}, entropy = {};
  for (const h of heads) {
    const att = (s, p) => { const o = at(s, p.id); return (o && o.attention && o.attention[h.id]) || null; };
    const ml = steps.map((s) => { const v = prompts.map((p) => (att(s, p) || {}).max_logit).filter(isNum); return v.length ? Math.max(...v) : null; });
    const en = steps.map((s) => mean(prompts.map((p) => (att(s, p) || {}).entropy)));
    maxLogit[h.id] = ml; entropy[h.id] = en;   // every head gets a row; null = not recorded
  }
  const M = metric === "margin" ? { name: "logit margin", short: "margin", unit: "logits", tip: (v) => "" }
                                : { name: "log P(target)", short: "log P", unit: "nats", tip: (v) => (isNum(v) ? ` (P × ${Math.exp(v).toPrecision(3)})` : "") };
  return { steps, heads, prompts, at, base, scal, keys, meanP, meanLogP, meanMargin, correct, kinds, importance, directLoss, gap, floor, mlpEffects, promptGroups, deltaIn, ivs, layerEffects, groups, members, answerAttn, maxLogit, entropy, metric, M };
}

// ------------------------------------------------------------ generic line chart
function lineChart(box, D, series, opts) {
  box.innerHTML = "";
  const W = opts.w || 640, H = opts.h || 240, ml = 46, mr = 12, mt = 10, mb = 34;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label }, box);
  const steps = D.steps, x0 = steps[0], x1 = Math.max(steps[steps.length - 1], x0 + 1);
  const all = series.flatMap((s) => s.values).filter(isNum);
  let y0 = opts.y0 ?? Math.min(0, ...all), y1 = opts.y1 ?? (all.length ? Math.max(...all) * 1.05 : 1);
  if (y1 <= y0) y1 = y0 + 1;
  const X = (s) => ml + (s - x0) / (x1 - x0) * (W - ml - mr), Y = (v) => mt + (1 - (v - y0) / (y1 - y0)) * (H - mt - mb);
  const ax = el("g", { class: "axis" }, svg);
  const yt = opts.yticks || [0, .25, .5, .75, 1].map((f) => y0 + f * (y1 - y0));
  for (const v of yt) {
    el("line", { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), class: "gridline" }, ax);
    el("text", { x: ml - 6, y: Y(v) + 4, "text-anchor": "end" }, ax).textContent = opts.yfmt ? opts.yfmt(v) : v.toFixed(2);
  }
  const raw = (x1 - x0) / 5, mag = Math.pow(10, Math.floor(Math.log10(raw))), ts = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((t) => t >= raw);
  for (let t = Math.ceil(x0 / ts) * ts; t <= x1; t += ts) el("text", { x: X(t), y: H - mb + 15, "text-anchor": "middle" }, ax).textContent = fmtStep(t);
  el("text", { x: (ml + W - mr) / 2, y: H - 4, "text-anchor": "middle" }, ax).textContent = "optimiser step";
  for (const m of opts.marks || []) {           // e.g. steps where a dynamic group's membership changes
    el("line", { x1: X(m.step), x2: X(m.step), y1: mt, y2: H - mb, stroke: "var(--text-dim)", "stroke-dasharray": "2 3", "stroke-width": 1, "data-mark": m.step, "pointer-events": "none" }, svg);
  }
  for (const r of opts.refs || []) {
    el("line", { x1: ml, x2: W - mr, y1: Y(r.v), y2: Y(r.v), stroke: "var(--text-dim)", "stroke-dasharray": "4 3", "stroke-width": 1 }, svg);
    el("text", { x: W - mr, y: Y(r.v) - 4, "text-anchor": "end", class: "axis" }, svg).textContent = r.label;
  }
  for (const s of series) {
    let d = "", pen = false;
    steps.forEach((st, i) => { const v = s.values[i]; if (!isNum(v)) { pen = false; return; } d += (pen ? "L" : "M") + X(st).toFixed(1) + " " + Y(v).toFixed(1); pen = true; });
    el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "data-series": s.key }, svg);
    const li = s.values.map(isNum).lastIndexOf(true);
    if (li >= 0) el("circle", { cx: X(steps[li]), cy: Y(s.values[li]), r: 3.5, fill: s.color }, svg);
  }
  const cross = el("line", { y1: mt, y2: H - mb, stroke: "var(--text-dim)", visibility: "hidden", "pointer-events": "none" }, svg);
  const hit = el("rect", { x: ml, y: mt, width: W - ml - mr, height: H - mt - mb, fill: "transparent" }, svg);
  hit.addEventListener("pointermove", (e) => {
    const r = svg.getBoundingClientRect(), sx = (e.clientX - r.left) / r.width * W, target = x0 + (sx - ml) / (W - ml - mr) * (x1 - x0);
    let i = 0; steps.forEach((s, j) => { if (Math.abs(s - target) < Math.abs(steps[i] - target)) i = j; });
    cross.setAttribute("x1", X(steps[i])); cross.setAttribute("x2", X(steps[i])); cross.setAttribute("visibility", "visible");
    showTip(`<b>step ${fmtStep(steps[i])}</b>` + series.map((s) => `<br>${esc(s.label)}: ${opts.vfmt ? opts.vfmt(s.values[i]) : fmtP(s.values[i])}`).join("") +
      (opts.extraTip ? opts.extraTip(i) : ""), e.clientX, e.clientY);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
}
function spark(values, color) {
  const v = values.filter(isNum);
  if (v.length < 2) return "";
  const lo = Math.min(...v), hi = Math.max(...v), n = values.length;
  let d = "", pen = false;
  values.forEach((x, i) => { if (!isNum(x)) { pen = false; return; } d += (pen ? "L" : "M") + (i / (n - 1) * 100).toFixed(2) + " " + (24 - (hi > lo ? (x - lo) / (hi - lo) : .5) * 22).toFixed(2); pen = true; });
  return `<svg viewBox="0 0 100 26" preserveAspectRatio="none"><path d="${d}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke"/></svg>`;
}

// ------------------------------------------------------------ heatmap (heads × steps)
function heatmap(box, D, values, color, fmt, label, rowsIn, colorValues) {
  box.innerHTML = "";
  // rows: heads by default (last layer on top); or e.g. layers [{id, layer, label}]
  const rows = rowsIn || [...D.heads].sort((a, b) => b.layer - a.layer || a.head - b.head);
  // many heads (e.g. GPT-2's 144): thinner rows, one label per layer
  const dense = rows.length > 24, rowH = dense ? Math.max(4, Math.floor(576 / rows.length)) : 22, gap = dense ? 0 : 1;
  const W = 640, ml = 52, mr = 8, mt = 4, mb = 34, H = mt + rows.length * rowH + mb;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label, style: `max-width:${Math.round(W * 1.15)}px` }, box);
  const n = D.steps.length, cw = (W - ml - mr) / Math.max(1, n);
  rows.forEach((h, r) => {
    const y = mt + r * rowH;
    const firstOfLayer = r === 0 || rows[r - 1].layer !== h.layer;
    if (!dense) el("text", { x: ml - 8, y: y + rowH / 2 + 4, "text-anchor": "end", class: "axis", "font-family": "ui-monospace, Menlo, monospace" }, svg).textContent = h.label || `L${h.layer} H${h.head}`;
    else if (firstOfLayer) {
      const n = rows.filter((x) => x.layer === h.layer).length;
      el("text", { x: ml - 8, y: y + (n * rowH) / 2 + 4, "text-anchor": "end", class: "axis", "font-family": "ui-monospace, Menlo, monospace" }, svg).textContent = `L${h.layer}`;
    }
    if (r > 0 && rows[r - 1].layer !== h.layer) el("line", { x1: ml, x2: W - mr, y1: y - 0.5, y2: y - 0.5, stroke: "var(--panel)", "stroke-width": 2 }, svg);
    values[h.id].forEach((v, i) => {
      const c = el("rect", { x: ml + i * cw, y: y + gap, width: cw + 0.4, height: rowH - 2 * gap + (dense ? 0.4 : 0), fill: color(colorValues ? colorValues[h.id][i] : v), "data-head": h.id, "data-step": D.steps[i] }, svg);
      hover(c, () => `<b>${h.label || h.id}</b> · step ${fmtStep(D.steps[i])}<br>${fmt(v, h.id, i)}`);
    });
  });
  const ax = el("g", { class: "axis" }, svg), x0 = D.steps[0], x1 = D.steps[n - 1];
  const raw = Math.max(1, (x1 - x0) / 5), mag = Math.pow(10, Math.floor(Math.log10(raw))), ts = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((t) => t >= raw);
  for (let t = Math.ceil(x0 / ts) * ts; t <= x1; t += ts) {
    const i = D.steps.reduce((b, s, j) => (Math.abs(s - t) < Math.abs(D.steps[b] - t) ? j : b), 0);
    el("text", { x: ml + (i + 0.5) * cw, y: H - mb + 15, "text-anchor": "middle" }, ax).textContent = fmtStep(t);
  }
  el("text", { x: (ml + W - mr) / 2, y: H - 4, "text-anchor": "middle" }, ax).textContent = "optimiser step (one column per recorded step)";
}

// ------------------------------------------------------------ render
function render() {
  const run = RUN, D = derive(run), st = run.status || {}, last = D.steps.length - 1, s = D.steps[last];
  const info = run.run || {}, m = run.metrics || {};
  $("run-chip").textContent = `${info.name || info.id} · seed ${info.seed ?? "?"}`;
  const live = st.state === "running";
  $("status-chip").className = "chip status " + (live ? "live" : "done");
  $("status-chip").textContent = live ? "training" : "finished";
  const total = st.total_steps || null;
  $("progress-text").textContent = total ? `step ${fmtStep(s)} of ${fmtStep(total)} (${(100 * s / total).toFixed(0)}%)` : `step ${fmtStep(s)}`;
  $("progress-fill").style.width = total ? Math.min(100, 100 * s / total) + "%" : "100%";
  $("sampling-text").textContent = `${run.probe.interval ? `probed every ${run.probe.interval} optimiser steps` : "probed at chosen optimiser steps"} · ${D.steps.length} recorded steps · ${D.prompts.length} probe prompts × ${D.heads.length} heads`;

  // KPIs
  const chance = info.chance || {};
  const accKey = D.keys.find((k) => /acc/i.test(k));
  const accSeries = accKey ? D.steps.map((x) => (D.scal[x] || {})[accKey] ?? null) : null;
  const lossSeries = D.steps.map((x) => (D.scal[x] || {}).train_loss ?? null);
  const lastNum = (a) => { for (let i = a.length - 1; i >= 0; i--) if (isNum(a[i])) return a[i]; return null; };
  const kpis = [
    { k: "optimiser step", v: fmtStep(s), s: live ? "training in progress" : "training finished", id: "kpi-step" },
    accSeries ? { k: accKey.replace(/_/g, " "), v: pct(lastNum(accSeries)), s: isNum(chance.copy_random_context_label) ? `chance ${pct(chance.copy_random_context_label)} (random context label) · ${pct(chance.uniform_label)} uniform` : "", sp: spark(accSeries, "var(--s3)"), id: "kpi-acc" } : null,
    { k: "training loss", v: isNum(lastNum(lossSeries)) ? lastNum(lossSeries).toFixed(4) : "—", s: "latest sampled training batch", sp: spark(lossSeries, "var(--s2)"), id: "kpi-loss" },
    { k: "probe prompts predicted correctly", v: `${D.correct[last]} / ${D.prompts.length}`, s: "baseline top-1 equals the expected token", sp: spark(D.correct, "var(--s1)"), id: "kpi-correct" },
    { k: "mean P(expected token), probes", v: fmtP(D.meanP[last]), s: `log P ${isNum(D.meanLogP[last]) ? D.meanLogP[last].toFixed(4) : "—"} · margin ${isNum(D.meanMargin[last]) ? D.meanMargin[last].toFixed(2) : "—"} at step ${fmtStep(s)}`, sp: spark(D.meanMargin.some(isNum) ? D.meanMargin : D.meanLogP.some(isNum) ? D.meanLogP : D.meanP, "var(--s1)"), id: "kpi-meanp" },
  ].filter(Boolean);
  $("kpis").innerHTML = kpis.map((x) => `<div class="kpi" data-testid="${x.id}"><div class="k">${esc(x.k)}</div><div class="v">${x.v}</div><div class="s">${esc(x.s)}</div>${x.sp || ""}</div>`).join("");

  const answerRows = (run.answer_summary || {}).rows || [];
  $("answers-panel").style.display = answerRows.length ? "" : "none";
  $("answers-groups").innerHTML = "";
  for (const group of [...new Set(answerRows.map((r) => r.group))]) {
    const rows = answerRows.filter((r) => r.group === group);
    const box = document.createElement("div");
    box.innerHTML = `<h3>${esc(group)}</h3><div class="chart"></div><table><thead><tr><th>Step</th><th>n</th><th>P(answer)</th><th>log P</th><th>Margin</th><th>Accuracy (n)</th><th>Retention</th></tr></thead><tbody>` +
      rows.map((r) => `<tr><td>${fmtStep(r.step)}</td><td>${esc(r.n)}/${esc(r.total)}</td><td>${fmtP(r.p_target)}</td><td>${fmtD(r.logprob)}</td><td>${fmtD(r.margin)}</td><td>${pct(r.accuracy)} (${esc(r.accuracy_n ?? r.n)})</td><td>${pct(r.retention)} (${esc(r.initially_correct)} initially correct)</td></tr>`).join("") + `</tbody></table>`;
    $("answers-groups").appendChild(box);
    lineChart(box.querySelector(".chart"), D, [
      {key: "accuracy", label: "answer accuracy", color: "var(--s1)", values: rows.map((r) => r.accuracy)},
      {key: "retention", label: "retention of initially correct probes", color: "var(--s2)", values: rows.map((r) => r.retention)}
    ], {y0: 0, y1: 1, label: group, vfmt: pct});
  }
  if (run.probe.measurement === "answers_only") {
    for (const id of ["importance-mean", "importance-zero", "groups", "answer-attn", "layers", "latest"]) {
      const node = $(id);
      if (node) node.closest("section").style.display = "none";
    }
  }

  // learning curves: unit-interval series share one axis
  const unitKeys = D.keys.filter((k) => k !== "train_loss" && D.steps.every((x) => { const v = (D.scal[x] || {})[k]; return v == null || (v >= 0 && v <= 1); }));
  const palette = ["var(--s3)", "var(--s2)"];
  const curves = unitKeys.map((k, i) => ({ key: k, label: k.replace(/_/g, " "), color: palette[i % 2], values: D.steps.map((x) => (D.scal[x] || {})[k] ?? null) }));
  curves.push({ key: "mean_p_target", label: "mean P(expected token) over probe prompts", color: "var(--s1)", values: D.meanP });
  const refs = isNum(chance.copy_random_context_label) ? [{ v: chance.copy_random_context_label, label: `chance ${pct(chance.copy_random_context_label)}` }] : [];
  lineChart($("curves"), D, curves, { y0: 0, y1: 1, refs, label: "Learning curves", vfmt: (v) => fmtP(v) });
  $("curves-hint").textContent = unitKeys.length ? (info.eval_hook || "metric from the recorder's eval hook") + " · plus probe-prompt probability" : "probe-prompt probability";
  $("curves-legend").innerHTML = curves.map((c) => `<span><span class="sw" style="background:${c.color}"></span>${esc(c.label)}</span>`).join("") +
    (refs.length ? `<span><span class="sw dash"></span>chance: copy a random label from the context</span>` : "");
  const lossVals = lossSeries.filter(isNum);
  if (lossVals.length) lineChart($("loss"), D, [{ key: "train_loss", label: "training loss", color: "var(--s2)", values: lossSeries }], { y0: 0, label: "Training loss", vfmt: (v) => (isNum(v) ? v.toFixed(4) : "—"), yfmt: (v) => v.toFixed(2) });
  else $("loss").innerHTML = `<p class="empty">no training loss recorded yet</p>`;

  // heatmaps
  // colour scales: 95th percentile of |Δ| (larger values clipped, exact on hover). Single heads share
  // one scale across mean and zero ablation; whole layers get their own (their effects are far larger)
  const p95 = (series) => {
    const v = series.flat().filter(isNum).map(Math.abs).sort((a, b) => a - b);
    return Math.max(0.05, v.length ? v[Math.floor(0.95 * (v.length - 1))] : 0.05);
  };
  const ext = p95(D.kinds.flatMap((k) => Object.values(D.importance[k] || {})));
  const extLayers = p95(D.kinds.flatMap((k) => Object.values(D.layerEffects[k] || {})));
  const ramp = `<span class="ramp" style="background:linear-gradient(90deg, var(--neg), var(--mid), var(--pos))"></span>`;
  const maxOf = (a) => { const v = a.filter(isNum); return v.length ? Math.max(...v) : null; };
  const fRepeat = maxOf(D.floor.repeat), fOffset = maxOf(D.floor.offset);
  const floorNote = isNum(fRepeat) ? `<span data-testid="floor-note">measured against an untouched copy of each prompt in the same forward pass. Numerical floor: two untouched copies differ by at most ${fRepeat.toPrecision(2)} ${D.M.unit}; the separate baseline pass differs by up to ${isNum(fOffset) ? fOffset.toPrecision(2) : "—"} (removed by the pairing).</span>` : "";
  // verdicts (circuitreel.stats): only cells whose 95% interval over the probe prompts excludes 0 and whose
  // |mean| reaches min_effect are coloured; the rest are drawn neutral. Cells without a verdict yet (a live
  // step newer than the last stats.json, or a page rendered without stats) keep their colour and say so.
  const S = STATS && STATS.metric === D.metric ? STATS : null;
  const vAt = (iid, i) => (S && S.steps[i] === D.steps[i] && S.cells[iid] ? S.cells[iid][i] : undefined);
  const judged = (kind, vals) => Object.fromEntries(Object.entries(vals).map(([id, ser]) => [id, ser.map((v, i) => {
    const r = vAt(`${kind}/${id}`, i);
    return isNum(v) && r && r[0] !== "detected" ? 0 : v;
  })]));
  const VTXT = { detected: "detected", small: "small: below the minimum effect", uncertain: "uncertain: the interval includes 0",
                 within_noise: "within the numerical floor" };
  const verdict = (kind) => (v, id, i) => {
    if (!isNum(v)) return "";
    const r = vAt(`${kind}/${id}`, i);
    if (r === undefined) return S ? "<br><i>verdict pending</i>" : "";
    if (!r) return "";
    return `<br>${VTXT[r[0]] || r[0]} · 95% interval [${fmtD(r[1])}, ${fmtD(r[2])}] over ${S.n_prompts} prompts`;
  };
  const tip = (kind, f) => (v, id, i) => f(v) + verdict(kind)(v, id, i);
  const verdictNote = S ? `<span data-testid="verdict-note">coloured: the 95% interval over the ${S.n_prompts} probe prompts excludes 0 and |Δ| ≥ ${S.min_effect} ${D.M.unit}; other cells are drawn neutral (hover for the verdict). One run: other seeds or a control run can differ.${S.n_prompts < S.min_prompts ? ` Fewer than ${S.min_prompts} prompts: the intervals are too narrow, so treat the colours as provisional.` : ""}</span>` : "";
  const scaleNote = (e) => `<span>scale ±${e.toFixed(2)} ${D.M.unit} (95th percentile of |Δ|; larger values clipped, exact values on hover)</span>`;
  $("importance-mean-hint").innerHTML = `mean Δ ${D.M.name} over probe prompts when one head's output is replaced by its mean (recorded intervention)`;
  for (const k of ["mean", "zero"]) {
    const vals = D.importance[k] || {};
    if (!Object.keys(vals).length) {
      $(`importance-${k}`).innerHTML = `<p class="empty">${k} ablation was not recorded in this run</p>`; $(`importance-${k}-legend`).innerHTML = ""; continue;
    }
    heatmap($(`importance-${k}`), D, vals, (v) => diverging(v, ext), tip(k, (v) => `${k} ablation: Δ ${D.M.name} = ${fmtD(v)}${D.M.tip(v)}`), `Head importance, ${k} ablation`, null, judged(k, vals));
    $(`importance-${k}-legend`).innerHTML = `<span>head helps (ablating lowers the ${D.M.short}) ${ramp} head hurts</span>${scaleNote(ext)}${verdictNote}${floorNote}`;
  }
  // patching panels (only when recorded): same cells as the ablation panels, different replacement
  const hasKind = (k) => Object.keys(D.importance[k] || {}).length > 0;
  $("patch-panel").style.display = hasKind("patch") ? "" : "none";
  if (hasKind("patch")) {
    heatmap($("importance-patch"), D, D.importance.patch, (v) => diverging(v, ext), tip("patch", (v) => `patched from the corrupted prompt: Δ ${D.M.name} = ${fmtD(v)}${D.M.tip(v)}`), "Head importance, patched from the corrupted prompt", null, judged("patch", D.importance.patch));
    $("importance-patch-hint").innerHTML = `mean Δ ${D.M.name} when one head's output is replaced by its output on the prompt's corrupted twin (recorded intervention). Only what differs between the two prompts is removed.`;
    $("importance-patch-legend").innerHTML = `<span>head carries what distinguishes the prompt ${ramp} head hurts</span>${scaleNote(ext)}${verdictNote}`;
  }
  $("base-row").style.display = hasKind("base") ? "" : "none";
  if (hasKind("base")) {
    heatmap($("importance-base"), D, D.importance.base, (v) => diverging(v, ext), tip("base", (v) => `base-model output patched in: Δ ${D.M.name} = ${fmtD(v)}${D.M.tip(v)}`), "What fine-tuning changed, per head", null, judged("base", D.importance.base));
    $("importance-base-hint").innerHTML = `mean Δ ${D.M.name} when one head's output is replaced by the base model's output for that head on the same prompt (recorded intervention). Step 0 is 0 when training starts from the base model.`;
    $("importance-base-legend").innerHTML = `<span>the change to this head helps ${ramp} the change hurts</span>${scaleNote(ext)}${verdictNote}`;
    const lb = D.layerEffects.base || {};
    if (Object.keys(lb).length) {
      const rows = Object.keys(lb).map((id) => ({ id, layer: +id.replace("layer_L", ""), label: id.replace("layer_", "") })).sort((a, b) => b.layer - a.layer);
      const extB = p95(Object.values(lb));
      heatmap($("layers-base"), D, lb, (v) => diverging(v, extB), tip("base", (v) => `all heads of the layer set to their base-model outputs: Δ ${D.M.name} = ${fmtD(v)}`), "What fine-tuning changed, per layer", rows, judged("base", lb));
      $("layers-base-hint").textContent = `all recorded heads of a layer set to their base-model outputs together, Δ ${D.M.name}, mean over probe prompts`;
      $("layers-base-legend").innerHTML = `<span>the change to this layer's attention helps ${ramp} hurts</span>${scaleNote(extB)}${verdictNote}`;
    } else { $("layers-base").innerHTML = `<p class="empty">no layer groups in this run</p>`; $("layers-base-hint").textContent = ""; $("layers-base-legend").innerHTML = ""; }
  }
  // direct effect and the gap to the measured effect (only when the run recorded direct attribution)
  const dk = ["mean", "zero"].find((k) => Object.keys(D.directLoss[k] || {}).length);
  $("direct-row").style.display = dk ? "" : "none";
  if (dk) {
    const how = dk === "mean" ? "replaced by its mean" : "set to 0";
    heatmap($("direct"), D, D.directLoss[dk], (v) => diverging(v, ext), (v) => `direct path only: Δ logit margin = ${fmtD(v)}`, "Direct effect per head over training");
    $("direct-hint").innerHTML = `computed, not an intervention: the change in logit margin if the head's output were ${how} and nothing downstream reacted (output projection → final norm, frozen → unembedding)`;
    $("direct-legend").innerHTML = `<span>head writes towards the answer ${ramp} head writes against it</span>${scaleNote(ext)}<span>same scale as the ablation panels</span>`;
    const gv = D.gap[dk] || {};
    if (Object.keys(gv).length) {
      const extGap = p95(Object.values(gv));
      heatmap($("gap"), D, gv, (v) => diverging(v, extGap), (v) => (isNum(v) ? `measured Δ − direct Δ = ${fmtD(v)} logits` : "head not ablated at this step"), "Measured minus direct effect per head over training");
      $("gap-hint").innerHTML = `measured ${dk}-ablation Δ logit margin minus the direct Δ. Near 0: the head acts directly on the answer.`;
      $("gap-legend").innerHTML = `<span>head also works through later layers (measured loss larger than direct) ${ramp} later layers make up for the loss, or the head's indirect effect opposes its direct one</span>${scaleNote(extGap)}`;
    } else { $("gap").innerHTML = `<p class="empty">no ${dk} ablation of single heads on the logit margin to compare with</p>`; $("gap-hint").textContent = ""; $("gap-legend").innerHTML = ""; }
  }
  // do heads share the work? joint ablation of the top-k answer-attending heads vs the sum of their parts vs a random control
  const gk = D.groups.mean ? "mean" : D.groups.zero ? "zero" : null;
  if (gk) {
    const G = D.groups[gk];
    const series = [{ key: "top", label: `top-${G.k} answer-attending heads, ablated together`, color: "var(--neg)", values: G.top },
                    { key: "sum", label: `sum of the same heads' individual effects`, color: "var(--s1)", values: G.sumParts }];
    if (G.random) series.push({ key: "random", label: `${G.k} random other heads from the same layers, together (control)`, color: "var(--text-dim)", values: G.random });
    const vals = series.flatMap((x) => x.values).filter(isNum);
    const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), pad = 0.05 * (hi - lo || 1);
    // membership of the dynamic groups can change between steps: mark it, and list members on hover
    const mem = (st) => (D.members[st] || {});
    const ctrlName = `random${G.k}`;
    const marks = D.steps.filter((st, i) => i > 0 && (mem(st)[G.topName] || []).join() !== (mem(D.steps[i - 1])[G.topName] || []).join())
      .map((st) => ({ step: st }));
    lineChart($("groups"), D, series, { y0: lo - pad, y1: hi + pad, refs: [{ v: 0, label: "no effect" }], label: "Joint vs individual head effects",
      vfmt: (v) => (isNum(v) ? fmtD(v) + " " + D.M.unit : "—"), yfmt: (v) => v.toFixed(1), marks,
      extraTip: (i) => { const m = mem(D.steps[i]); return m[G.topName] ? `<br><span class="mono">top-${G.k}: ${m[G.topName].join(", ")} · control: ${(m[ctrlName] || []).join(", ")}</span>` : ""; } });
    const latest = (D.members[s] || {})[G.topName];
    $("groups-hint").innerHTML = `Δ ${D.M.name}, ${gk} ablation, mean over probe prompts. A joint effect far below the sum of parts means the heads back each other up; the random group is the control. ` +
      `Dotted lines: the top-${G.k} membership changed (${marks.length}×), so jumps there compare different heads.` +
      (latest ? ` Top-${G.k} at step ${fmtStep(s)}: <span class="mono">${latest.join(", ")}</span>` : "");
    $("groups-legend").innerHTML = series.map((x) => `<span><span class="sw" style="background:${x.color}"></span>${esc(x.label)}</span>`).join("");
  } else {
    $("groups").innerHTML = `<p class="empty">no group ablations in this run (needs answer_group_k and target tokens that occur earlier in the probe prompts)</p>`;
    $("groups-hint").textContent = ""; $("groups-legend").innerHTML = "";
  }
  // MLP layers (only when the run has MLP taps): the kind shown is the first recorded of base, mean, zero
  const mk = ["base", "mean", "zero", "patch"].find((k) => Object.keys((D.mlpEffects || {})[k] || {}).length);
  $("mlp-panel").style.display = mk ? "" : "none";
  if (mk) {
    const rows = Object.keys(D.mlpEffects[mk]).map((id) => ({ id, layer: +id.replace("mlp_L", ""), label: id.replace("mlp_", "MLP ") })).sort((a, b) => b.layer - a.layer);
    const extM = p95(Object.values(D.mlpEffects[mk]));
    const what = { base: "set to its base-model output", mean: "replaced by its mean output", zero: "set to 0", patch: "replaced by its output on the corrupted prompt" }[mk];
    heatmap($("mlp"), D, D.mlpEffects[mk], (v) => diverging(v, extM), (v) => `the layer's MLP ${what}: Δ ${D.M.name} = ${fmtD(v)}`, "MLP layers over training", rows);
    $("mlp-hint").textContent = `each layer's whole MLP output ${what} (recorded intervention), Δ ${D.M.name}, mean over probe prompts` +
      (D.kinds.length > 1 ? ` · other recorded kinds (${D.kinds.filter((k) => k !== mk).join(", ")}) are in run.json` : "");
    $("mlp-legend").innerHTML = `<span>${mk === "base" ? "the change to this MLP helps" : "MLP helps"} ${ramp} ${mk === "base" ? "hurts" : "MLP hurts"}</span>${scaleNote(extM)}`;
  }
  // layers (and MLPs) split by prompt group: pooling hides effects of opposite sign in different groups
  const gnames = Object.keys(D.promptGroups);
  const bk = ["base", "mean", "zero", "patch"].find((k) => D.ivs.some((d) => d.kind === k && (d.target === "layer" || d.target === "mlp")));
  $("bygroup-panel").style.display = gnames.length > 1 && bk ? "" : "none";
  if (gnames.length > 1 && bk) {
    const defs = D.ivs.filter((d) => d.kind === bk && (d.target === "layer" || d.target === "mlp"));
    const rows = defs.map((d) => { const name = d.id.split("/")[1], mlp = d.target === "mlp"; const layer = +name.replace(/^(layer|mlp)_L/, "");
      return { id: name, layer, label: (mlp ? "MLP " : "attn ") + "L" + layer, mlp }; }).sort((a, b) => b.layer - a.layer || (a.mlp ? 1 : -1));
    const per = Object.fromEntries(gnames.map((g) => [g, Object.fromEntries(defs.map((d) => [d.id.split("/")[1], D.deltaIn(d.id, D.promptGroups[g])]))]));
    const extG = p95(gnames.flatMap((g) => Object.values(per[g])));
    const box = $("bygroup"); box.innerHTML = "";
    for (const g of gnames) {
      const div = document.createElement("div"); div.className = "mult"; div.dataset.testid = "bygroup-" + g;
      div.innerHTML = `<h3>${esc(g)} <span class="sub">${D.promptGroups[g].length} prompts</span></h3><div class="chart"></div>`;
      box.appendChild(div);
      heatmap(div.querySelector(".chart"), D, per[g], (v) => diverging(v, extG), (v) => `${esc(g)}: Δ ${D.M.name} = ${fmtD(v)}`, `Layers for prompt group ${g}`, rows);
    }
    const what = { base: "set to its base-model output", mean: "replaced by its mean output", zero: "set to 0", patch: "replaced by its output on the corrupted prompt" }[bk];
    $("bygroup-hint").textContent = `each layer's attention (all recorded heads together)${defs.some((d) => d.target === "mlp") ? " and MLP" : ""} ${what}, Δ ${D.M.name}, averaged within each prompt group. Groups come from the prompt labels ("group: text").`;
    $("bygroup-legend").innerHTML = `<span>${bk === "base" ? "the change helps this group" : "helps this group"} ${ramp} hurts</span>${scaleNote(extG)}<span>one scale for all groups</span>`;
  }
  // whole layers
  const lk = D.layerEffects.mean && Object.keys(D.layerEffects.mean).length ? "mean" : D.layerEffects.zero && Object.keys(D.layerEffects.zero).length ? "zero" : null;
  if (lk) {
    const rows = Object.keys(D.layerEffects[lk]).map((id) => ({ id, layer: +id.replace("layer_L", ""), label: id.replace("layer_", "") }))
      .sort((a, b) => b.layer - a.layer);
    heatmap($("layers"), D, D.layerEffects[lk], (v) => diverging(v, extLayers), tip(lk, (v) => `all heads of the layer, ${lk} ablation: Δ ${D.M.name} = ${fmtD(v)}`), "Whole-layer ablation", rows, judged(lk, D.layerEffects[lk]));
    $("layers-hint").textContent = `all recorded heads of a layer ablated together (${lk} ablation), Δ ${D.M.name}, mean over probe prompts`;
    $("layers-legend").innerHTML = `<span>layer helps ${ramp} layer hurts</span>${scaleNote(extLayers)}${verdictNote}`;
  } else { $("layers").innerHTML = `<p class="empty">no layer ablations in this run</p>`; $("layers-hint").textContent = ""; $("layers-legend").innerHTML = ""; }
  heatmap($("answer-attn"), D, D.answerAttn, (v) => (isNum(v) ? viridis(v) : "var(--mid)"), (v) => `attention on the answer: ${fmtP(v)}`, "Attention on the answer over training");
  $("answer-legend").innerHTML = `<span>0 <span class="ramp" style="background:linear-gradient(90deg, ${[0, .25, .5, .75, 1].map(viridis).join(",")})"></span> 1</span><span>correlational: attention shows where a head looks, not whether it matters</span>`;

  // attention logit and entropy over training (sequential colour, own range each)
  const anyNum = (series) => Object.values(series).some((v) => v.some(isNum));
  const hasStats = anyNum(D.maxLogit);
  $("attn-stats-row").style.display = hasStats ? "" : "none";
  if (hasStats) {
    const range = (series) => { const v = Object.values(series).flat().filter(isNum); return [Math.min(...v), Math.max(...v)]; };
    const seq = ([lo, hi]) => (v) => (isNum(v) ? viridis(hi > lo ? (v - lo) / (hi - lo) : 0.5) : "var(--mid)");
    const rampOf = ([lo, hi], f) => `<span>${f(lo)} <span class="ramp" style="background:linear-gradient(90deg, ${[0, .25, .5, .75, 1].map(viridis).join(",")})"></span> ${f(hi)}</span>`;
    const rl = range(D.maxLogit);
    heatmap($("max-logit"), D, D.maxLogit, seq(rl), (v) => (isNum(v) ? `max attention logit: ${v.toFixed(2)}` : "not recorded"), "Max attention logit per head over training");
    $("max-logit-legend").innerHTML = `${rampOf(rl, (x) => x.toFixed(1))}<span>q·k·scale before the softmax, largest over every query and key of every probe prompt</span>`;
    if (anyNum(D.entropy)) {
      const re = range(D.entropy);
      heatmap($("entropy"), D, D.entropy, seq(re), (v) => (isNum(v) ? `mean attention entropy: ${v.toFixed(3)} nats` : "not recorded"), "Attention entropy per head over training");
      $("entropy-legend").innerHTML = `${rampOf(re, (x) => x.toFixed(2) + " nats")}<span>low: the head puts its mass on one key at most positions</span>`;
    }
  }

  // per-prompt small multiples
  const pbox = $("prompts"); pbox.innerHTML = "";
  for (const p of D.prompts) {
    const div = document.createElement("div"); div.className = "mult"; div.dataset.testid = "prompt-" + p.id;
    const vals = D.steps.map((x) => D.base(D.at(x, p.id)));
    const o = D.at(s, p.id), pred = o && o.baseline ? tokenString(run, o.baseline.top_id) : null;
    div.innerHTML = `<h3>${p.tokens.map((t, i) => tok(p, i)).join(" ")} → ${esc(p.target)}</h3><div class="sub">P(${esc(p.target)}) now <b data-testid="p-${p.id}">${fmtP(vals[last])}</b> · predicts <b class="mono">${esc(pred ?? "—")}</b></div><div class="chart"></div>`;
    pbox.appendChild(div);
    lineChart(div.querySelector(".chart"), D, [{ key: "p", label: `P(${p.target})`, color: "var(--s1)", values: vals }], { w: 320, h: 150, y0: 0, y1: 1, yticks: [0, .5, 1], label: `P(${p.target}) for ${p.tokens.join(" ")}` });
  }

  // latest attention per prompt: heads × tokens
  let rows = [...D.heads].sort((a, b) => b.layer - a.layer || a.head - b.head);
  const LIMIT = 16, SHOW = 12;
  let subset = "";
  if (rows.length > LIMIT) {          // too many to draw per prompt: show the heads with the largest measured effect now
    // rank by the largest measured effect at any recorded step: at saturation (P ≈ 1) the
    // latest-step effects are all ~0 and would make the choice arbitrary
    const imp = D.importance.mean && Object.keys(D.importance.mean).length ? D.importance.mean : (D.importance.zero || {});
    const eff = (h) => Math.max(0, ...(imp[h.id] || []).filter(isNum).map(Math.abs));
    const keep = new Set([...rows].sort((a, b) => eff(b) - eff(a)).slice(0, SHOW).map((h) => h.id));
    rows = rows.filter((h) => keep.has(h.id));
    subset = ` · showing the ${SHOW} of ${D.heads.length} heads with the largest |Δ ${D.M.name}| at any recorded step; every head is in the heatmaps above and in run.json`;
  }
  $("latest-hint").innerHTML = `step ${fmtStep(s)} · each grid: rows = heads, columns = prompt tokens with their positions, cell = attention from the final (highlighted) query token${subset}`;
  const lbox = $("latest"); lbox.innerHTML = "";
  for (const p of D.prompts) {
    const div = document.createElement("div"); div.className = "mult";
    div.innerHTML = `<h3>${p.tokens.map((t, i) => tok(p, i)).join(" ")} → ${esc(p.target)}</h3>`;
    const o = D.at(s, p.id), T = p.query_position + 1, cw = 30, rh = 16, ml = 46, mt = 28;
    const W = ml + T * cw + 4, H = mt + rows.length * rh + 4;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": `attention for ${p.tokens.join(" ")}` }, div);
    p.tokens.forEach((t, i) => {
      const tx = el("text", { x: ml + i * cw + cw / 2, y: 12, "text-anchor": "middle", "font-size": 12, "font-weight": 600, "font-family": "ui-monospace, Menlo, monospace" }, svg);
      tx.textContent = t; tx.style.fill = i === p.query_position ? "var(--accent)" : "var(--text)";
      el("text", { x: ml + i * cw + cw / 2, y: 24, "text-anchor": "middle", class: "axis", "font-size": 9 }, svg).textContent = String(i);
    });
    rows.forEach((h, r) => {
      el("text", { x: ml - 6, y: mt + r * rh + rh / 2 + 4, "text-anchor": "end", class: "axis", "font-family": "ui-monospace, Menlo, monospace" }, svg).textContent = `L${h.layer}H${h.head}`;
      const w = o && o.attention && o.attention[h.id] ? o.attention[h.id].weights : null;
      for (let i = 0; i < T; i++) {
        const v = w ? w[i] : null;
        const c = el("rect", { x: ml + i * cw, y: mt + r * rh, width: cw - 1.5, height: rh - 1.5, rx: 1.5, fill: isNum(v) ? viridis(v) : "var(--mid)" }, svg);
        hover(c, () => `<b>${h.id}</b> · step ${fmtStep(s)}<br>final ${esc(p.tokens[p.query_position])}<sub>${p.query_position}</sub> → ${esc(p.tokens[i])}<sub>${i}</sub>: ${isNum(v) ? v.toFixed(4) : "not recorded"}`);
      }
    });
    lbox.appendChild(div);
  }

  // footer
  const iv = run.interventions, pr = run.probe, hw = m.hardware || {};
  $("meta").innerHTML = `
    <div><h3>Run</h3><dl><dt>id</dt><dd class="mono">${esc(info.id)}</dd><dt>task</dt><dd>${esc(info.task || "—")}</dd>
      <dt>model</dt><dd>${esc(info.model ? `${info.model.n_layers} layers × ${info.model.n_heads} heads, d_model ${info.model.d_model}` : "—")}</dd>
      <dt>started</dt><dd>${esc(info.created_utc || "—")}</dd>
      ${isNum(m.train_seconds) ? `<dt>training time</dt><dd>${m.train_seconds.toFixed(1)} s measured (${esc(hw.processor || "")}, ${esc(hw.torch_threads ?? "?")} thread)</dd>` : ""}
      <dt>format</dt><dd class="mono">${esc(run.format)} v${run.version}</dd></dl></div>
    ${interventionMeta(iv, esc)}
    <div><h3>Probe</h3><dl><dt>interval</dt><dd>every ${pr.interval} optimiser steps</dd><dt>step</dt><dd>${esc(pr.step_semantics)}</dd><dt>mode</dt><dd>${esc(pr.mode)}</dd><dt>attention</dt><dd>${esc(pr.attention_definition)}</dd></dl></div>`;
  tickUpdated();
}

function tickUpdated() {
  const st = RUN.status || {};
  if (!st.updated_utc) { $("updated-chip").textContent = ""; return; }
  const age = Math.max(0, Math.round((Date.now() - Date.parse(st.updated_utc)) / 1000));
  $("updated-chip").textContent = st.state === "running" && LIVE ? `updated ${age < 120 ? age + " s" : Math.round(age / 60) + " min"} ago` : `recorded ${st.updated_utc.replace("T", " ").replace("+00:00", " UTC")}`;
}

let lastStamp = (RUN.status || {}).updated_utc + "|" + RUN.steps.length;
async function poll() {
  try {
    const r = await fetch("run.json", { cache: "no-store" });
    if (r.ok) {
      const next = await r.json(), stamp = (next.status || {}).updated_utc + "|" + next.steps.length;
      if (stamp !== lastStamp) {
        RUN = next; lastStamp = stamp;
        try { const st = await fetch("stats.json", { cache: "no-store" }); if (st.ok) STATS = await st.json(); } catch (e) { /* keep the last verdicts */ }
        render();
      }
    }
  } catch (e) { /* server gone: keep the last view */ }
  if ((RUN.status || {}).state === "running") setTimeout(poll, 2000);
}

render();
setInterval(tickUpdated, 1000);
if (LIVE) setTimeout(poll, 2000);
window.__circuitreel = { get run() { return RUN; }, get stats() { return STATS; }, derive };
})();
