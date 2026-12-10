import {
  COND_LABEL,
  CONDITION_ORDER,
  HORIZON,
  attentionsFor,
  coarse,
  curvesFor,
  describe,
  meanHeads,
  nearestPoint,
  pathFor,
  pct,
  scaleLinear,
  spaceMarkerLabels,
  uniformWeights,
} from "./logic.mjs";

const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, text, parent) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== undefined && text !== null) n.textContent = String(text);
  if (parent) parent.appendChild(n);
  return n;
};

const SHORT_LABEL = {
  ln_wd1: "LayerNorm",
  sphere_bounded_wd0: "Sphere λ=0",
  sphere_rawhead_wd1: "Sphere λ=1 (raw)",
  sphere_bounded_wd1: "Sphere λ=1 (norm)",
  sphere_rawhead_wd0: "Sphere λ=0 (raw)",
};

const GLOSSARY = [
  { cat: "Mechanism", term: "Grokking", accent: true,
    def: "Delayed generalization: a network rapidly <b>memorizes</b> the training split (≈100% train accuracy) while test accuracy stays near chance, then abruptly jumps to ~100% tens of thousands of epochs later." },
  { cat: "Mechanism", term: "Uniform Attention", accent: true,
    def: "Attention scores are fixed at 0 before softmax, giving exact weights <b>[1/3, 1/3, 1/3]</b> over [a, b, =]. Data-dependent Q·K routing is disabled, turning attention into a fixed token average." },
  { cat: "Mechanism", term: "Positional Embeddings",
    def: "Learned vectors added to positions 0, 1, and 2. Even under uniform attention, they remain active—so the model still knows which slot each token came from (not a pure unordered bag of words)." },
  { cat: "Mechanism", term: "Slingshot Instability", accent: true,
    def: "Sharp transient drops in test (and sometimes train) accuracy occurring <b>after</b> reaching 99%. In our 5-epoch runs, LayerNorm drops 35–83% and normalized-head λ=1 drops 55–75%." },
  { cat: "Architecture", term: "Spherical Projection Πₛ", accent: true,
    def: "L2 normalization applied to the residual stream (x / ‖x‖, ε = 10⁻¹²), confining hidden activations to the unit hypersphere so radial weight growth cannot drive memorization." },
  { cat: "Architecture", term: "Normalized Head (τ=10)",
    def: "L2-normalizes both the final hidden state and unembedding rows, producing bounded cosine logits in [−10, +10]. Described in the paper text for all sphere models, but only coded for λ=0 in Table 3." },
  { cat: "Architecture", term: "Raw Linear Head",
    def: "Unconstrained linear projection W_U h. Used by LayerNorm and—in the authors' Table 3 notebook—by the λ=1 spherical model despite the paper text." },
  { cat: "Architecture", term: "Weight Decay (λ)",
    def: "AdamW decoupled L2 shrinkage (λ = 1.0 or 0.0). Crucial for standard LayerNorm grokking, yet conflicts with spherical projection: λ=0 with the normalized head is the only completely stable sphere setup." },
  { cat: "Evaluation", term: "Faithful vs. Dense Grid", accent: true,
    def: "The paper evaluates every <b>1,000 epochs</b> plus epoch 19,999 (21 checkpoints) and reports only the peak. Our dense grid logs every <b>5 epochs</b> (4,001 points) with train and test aligned after the same update." },
  { cat: "Evaluation", term: "Test-Rise Onset (C5)",
    def: "The authors' camera-ready rule: the first logged epoch where test accuracy is ≥ 10% and gains ≥ 5 percentage points within the next 100 epochs. Compared against Train-99 to test concurrent rise." },
  { cat: "Evaluation", term: "Matched Control (C4)",
    def: "Comparing uniform vs. learned attention under identical settings (LR 1e-4, AdamW β=(0.9, 0.98), same per-seed splits). Table 1 in the paper used β₂=0.999 and could not serve as a direct control." },
  { cat: "Evaluation", term: "Clopper–Pearson 95% CI",
    def: "Exact binomial confidence interval for the fraction of seeds hitting 100%. On seeds 11–40 (P6), raw-head λ=1 hits 7/30 (23.3%, CI [9.9%, 42.3%]), excluding the paper's 60% point estimate." },
];

const DATA = { curves: [], summary: null, attention: null, ext100k: [] };

const state = {
  step: 0,
  // Tab 1: Routing
  routeCond: "ln_wd1",
  routeMode: "uniform", // "uniform" | "avg" | "h0" | "h1" | "h2" | "h3"
  routePair: 0,
  // Tab 2: Delay & Scrubber
  delayCond: "ln_wd1",
  delayAtt: "uniform",
  delaySeed: 2,
  delayAll: false,
  delayCoarse: false,
  delayZoom: 20000,
  scrubEpoch: null,
  // Tab 3: Head x Decay
  cellCond: "sphere_bounded_wd1",
  cellSeed: 2,
  cellCoarse: false,
  // Tab 4: Scale
  extSeed: 2,
  // Tab 5: Glossary
  glCat: "All",
  glQuery: "",
};

async function load(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

function fmtEp(e) {
  return e === null || e === undefined ? "—" : e.toLocaleString("en-US");
}

function setStep(n) {
  state.step = Math.max(0, Math.min(5, Number(n)));
  state.scrubEpoch = null;
  document.querySelectorAll(".tabs button").forEach((b) => {
    b.setAttribute("aria-checked", String(Number(b.dataset.step) === state.step));
  });
  render();
}

// ------------------------------------------------------------------ Story header
function renderStory() {
  const titleEl = $("story-title");
  const textEl = $("story-text");
  const s = DATA.summary;

  if (state.step === 0) {
    titleEl.textContent = "Does removing attention remove the grokking delay?";
    textEl.innerHTML =
      `On <span class="hl-mono">(a + b) mod 113</span>, <a href="https://arxiv.org/abs/2603.05228v3" target="_blank" rel="noopener">Yıldırım (2026)</a> replaces learned attention with fixed uniform weights (<span class="hl-mono">1/3</span> each) and reports that transformers bypass grokking. Across <b>${s?.total_runs || 249} runs</b>, Table 3 holds (<span class="hl-accent">verdict: ${s?.verdict || "verified"}</span>), yet finer controls expose a residual delay in LayerNorm, mid-run crashes hidden by sparse logging, and a much lower 30-seed hit rate for λ=1.`;
    return;
  }

  if (state.step === 1) {
    titleEl.textContent = "One attention layer, three tokens — when does deleting routing help?";
    const c4 = s?.c4?.[state.routeCond];
    if (state.routeCond === "ln_wd1") {
      textEl.innerHTML =
        `In <b>LayerNorm (WD=1)</b>, learned attention memorizes quickly and stalls near 0–20% test accuracy for all 20,000 epochs (<span class="hl-mono">0/10</span> reach 99%). Fixing attention to <span class="hl-accent">uniform 1/3</span> brings all <span class="hl-accent">${c4 ? `${c4.uniform_earlier}/${c4.n_pairs}` : "10/10"}</span> seeds to 99% within 6k–15.6k epochs—a 4×–10× speedup.`;
    } else if (state.routeCond === "sphere_bounded_wd0") {
      textEl.innerHTML =
        `In <b>Bounded Sphere (λ=0)</b>, deleting attention is <i>not</i> what removes grokking: <b>learned attention</b> already reaches 99% test accuracy in 1,895–2,885 epochs—matching uniform attention (<span class="hl-mono">${c4 ? `${c4.uniform_earlier}/${c4.n_pairs}` : "6/10"}</span> faster, p = 0.38). The spherical geometry and bounded head alone do the work.`;
    } else {
      textEl.innerHTML =
        `In <b>Sphere (λ=1, raw head)</b>, uniform and learned attention perform similarly (<span class="hl-mono">${c4 ? `${c4.uniform_earlier}/${c4.n_pairs}` : "6/10"}</span> uniform earlier) and both struggle with noisy, slow generalization under weight decay.`;
    }
    return;
  }

  if (state.step === 2) {
    titleEl.textContent = "Speedup, residual delay, and what 1,000-epoch logging hides";
    const runs = curvesFor(DATA.curves, state.delayCond, state.delayAtt);
    const sel = runs.find((c) => c.seed === state.delaySeed) || runs[0];
    if (sel) {
      const dropTxt = sel.max_drawdown !== null && sel.max_drawdown !== undefined && sel.max_drawdown >= 0.01
        ? ` After 99%, it still suffers a <span class="hl-accent">${(100 * sel.max_drawdown).toFixed(1)}% crash</span> (${sel.drops_ge_1pt} drops ≥ 1 pt).`
        : sel.markers.test_99 !== null ? " Once above 99%, it stays flat (0 drops ≥ 1 pt)." : "";
      textEl.innerHTML = `<b>${COND_LABEL[state.delayCond]}</b> · ${state.delayAtt} · seed ${sel.seed}. ${describe(sel)}${dropTxt}`;
    } else {
      textEl.textContent = "Hover or drag along the chart to inspect exact train and test accuracy at any epoch.";
    }
    return;
  }

  if (state.step === 3) {
    titleEl.textContent = "The λ=1 twist: output head vs. weight decay";
    textEl.innerHTML =
      `The paper describes a <b>normalized 10·cos output head</b> for every sphere model, but the Table 3 code used a <b>raw linear head</b> for λ=1. Running all four cells shows why both matter: the normalized head fixes λ=1's peak count (<span class="hl-mono">10/10</span>), yet <span class="hl-accent">every seed still crashes 55–75% mid-run</span>. Only <b>normalized head + λ=0</b> stays flat.`;
    return;
  }

  if (state.step === 4) {
    titleEl.textContent = "Beyond 20,000 epochs and beyond 10 seeds";
    textEl.innerHTML =
      `Extending the 10 censored LayerNorm learned-attention seeds to <b>100,000 epochs</b> confirms 9/10 eventually grok at 36.7k–95.2k (seed 10 stays at 45.3%). Expanding Table 3 to <b>30 fresh seeds (11–40)</b> confirms <span class="hl-mono">40/40</span> for Sphere λ=0, while raw-head λ=1 hits 100% in only <span class="hl-accent">7/30 (23.3%)</span> versus the paper's 6/10 (60%).`;
    return;
  }

  titleEl.textContent = "Key concepts & terminology";
  textEl.innerHTML =
    `Plain-language definitions for the architectural mechanisms, metrics, and pre-registered controls used across this reproduction of <span class="hl-mono">arXiv:2603.05228v3</span>.`;
}

// ------------------------------------------------------------------ Tab 0: Overview
function renderOverview() {
  const box = $("overview-stage");
  const s = DATA.summary;
  box.innerHTML = "";

  const left = document.createElement("div");
  left.className = "ov-col-main";
  left.innerHTML = `
    <div class="ov-kicker">
      <span class="ov-kicker-title">Premise &amp; Key Findings</span>
      <span class="ov-badge">verdict · ${s?.verdict || "verified"}</span>
    </div>
    <div class="ov-item">
      <div class="ov-item-head">
        <span class="ov-item-title">1. Does deleting attention routing skip grokking?</span>
        <button type="button" class="ov-jump" data-jump="1">Explore routing →</button>
      </div>
      <p>Fixing attention to uniform <b>1/3</b> speeds up LayerNorm 4×–10× over learned attention (<b>10/10</b> seeds faster). Yet for <b>Bounded Sphere (λ=0)</b>, learned attention already generalizes in ~2k epochs—so the spherical geometry, not deleting attention, removes the delay.</p>
    </div>
    <div class="ov-item">
      <div class="ov-item-head">
        <span class="ov-item-title">2. Speedup vs. true concurrent learning</span>
        <button type="button" class="ov-jump" data-jump="2">Scrub curves →</button>
      </div>
      <p>On our aligned 5-epoch grid, <b>0/10</b> LayerNorm seeds generalize concurrently with memorization: test onset lags Train-99 by <b>+700 to +2,985 epochs</b>, and sharp mid-run slingshot crashes (35–83%) occur between the paper's 1,000-epoch checkpoints.</p>
    </div>
    <div class="ov-item">
      <div class="ov-item-head">
        <span class="ov-item-title">3. Both the normalized head and λ=0 are needed</span>
        <button type="button" class="ov-jump" data-jump="3">Inspect 2×2 →</button>
      </div>
      <p>Replacing λ=1's raw head (code) with the normalized <b>10·cos</b> head (paper text) lifts peak success from 3/10 to <b>10/10</b>, but every seed still collapses <b>55–75%</b> mid-training. Removing weight decay without the normalized head drops success to 2/10.</p>
    </div>
  `;

  const right = document.createElement("div");
  right.className = "ov-col-chart";
  right.innerHTML = `
    <div class="ov-kicker">
      <span class="ov-kicker-title">Table 3 · Seeds Reaching 100% (95% CI)</span>
      <button type="button" class="ov-jump" data-jump="4">40-seed &amp; 100k view →</button>
    </div>
    <div class="ov-chart-wrap" id="ov-chart-host"></div>
    <div class="ov-stats">
      <div>
        <span class="ov-stat-k">Sphere λ=0 (all seeds)</span>
        <span class="ov-stat-v">40 / 40</span>
        <span class="ov-stat-note">100.00% peak, 0 drops ≥ 1 pt</span>
      </div>
      <div>
        <span class="ov-stat-k">LayerNorm speedup</span>
        <span class="ov-stat-v">10 / 10</span>
        <span class="ov-stat-note">uniform 6–16k vs. learned 37–95k+</span>
      </div>
      <div>
        <span class="ov-stat-k">λ=1 extended caveat</span>
        <span class="ov-stat-v accent">7 / 30</span>
        <span class="ov-stat-note">23.3% at 100% vs. paper's 60%</span>
      </div>
    </div>
  `;

  box.append(left, right);
  box.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => setStep(Number(btn.dataset.jump)));
  });

  // Render clean borderless Table 3 dot-and-interval chart
  const svg = el("svg", { viewBox: "0 0 540 218", class: "ov-chart-svg", role: "img", "aria-label": "Table 3 success rates with 95% confidence intervals" });
  const x0 = 152, x1 = 446;
  const sx = scaleLinear([0, 1], [x0, x1]);

  // Subtle vertical gridlines
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    const x = sx(t);
    el("line", { x1: x, x2: x, y1: 28, y2: 186, class: "grid-line" }, null, svg);
    el("text", { x, y: 204, "text-anchor": "middle", class: "svg-tiny" }, `${Math.round(t * 100)}%`, svg);
  }
  el("line", { x1: x0, x2: x1, y1: 186, y2: 186, class: "axis-line" }, null, svg);

  // Legend at top
  const legY = 12;
  el("line", { x1: x0, x2: x0, y1: legY - 6, y2: legY + 4, stroke: "var(--ref)", "stroke-width": 2.6 }, null, svg);
  el("text", { x: x0 + 7, y: legY + 3, class: "svg-tiny" }, "paper (10)", svg);
  el("circle", { cx: x0 + 88, cy: legY - 1, r: 3.6, fill: "var(--ink)" }, null, svg);
  el("text", { x: x0 + 96, y: legY + 3, class: "svg-tiny" }, "ours 1–10", svg);
  el("circle", { cx: x0 + 178, cy: legY - 1, r: 3.6, fill: "var(--test)" }, null, svg);
  el("text", { x: x0 + 186, y: legY + 3, class: "svg-tiny" }, "ours 11–40 (95% CI)", svg);

  const rows = [
    { cid: "ln_wd1", name: "LayerNorm", sub: "WD = 1.0 · raw" },
    { cid: "sphere_rawhead_wd1", name: "Sphere λ=1", sub: "code · raw head" },
    { cid: "sphere_bounded_wd0", name: "Sphere λ=0", sub: "normalized head" },
  ];

  rows.forEach((row, idx) => {
    const cy = 54 + idx * 54;
    if (idx > 0) el("line", { x1: 0, x2: 540, y1: cy - 27, y2: cy - 27, stroke: "var(--hairline)" }, null, svg);

    el("text", { x: 0, y: cy - 2, class: "svg-label" }, row.name, svg);
    el("text", { x: 0, y: cy + 13, class: "svg-tiny" }, row.sub, svg);

    const pRow = s?.rows?.find((r) => r.condition === row.cid);
    const p6 = s?.p6?.[row.cid];
    if (!pRow || !p6) return;

    // Paper benchmark vertical bar
    const px = sx(pRow.paper_success / 10);
    el("line", { x1: px, x2: px, y1: cy - 16, y2: cy + 16, stroke: "var(--ref)", "stroke-width": 2.6, "stroke-linecap": "round" }, null, svg);

    // Seeds 1-10 (P2)
    const r10 = p6.seeds_1_10;
    if (r10?.n) {
      const y10 = cy - 6;
      const [lo, hi] = r10.clopper_pearson_95;
      el("line", { x1: sx(lo), x2: sx(hi), y1: y10, y2: y10, stroke: "var(--ink)", "stroke-width": 1.4, opacity: 0.45 }, null, svg);
      el("circle", { cx: sx(r10.rate), cy: y10, r: 4.2, fill: "var(--ink)" }, null, svg);
    }

    // Seeds 11-40 (P6)
    const r30 = p6.seeds_11_40;
    if (r30?.n) {
      const y30 = cy + 8;
      const [lo, hi] = r30.clopper_pearson_95;
      el("line", { x1: sx(lo), x2: sx(hi), y1: y30, y2: y30, stroke: "var(--test)", "stroke-width": 1.6, opacity: 0.65 }, null, svg);
      el("circle", { cx: sx(r30.rate), cy: y30, r: 4.2, fill: "var(--test)" }, null, svg);
    }

    // Right-hand exact counts
    el("text", { x: 538, y: cy - 2, "text-anchor": "end", class: "svg-sub", fill: "var(--ink)" },
      `${r10.success}/${r10.n} · ${r30.success}/${r30.n}`, svg);
    el("text", { x: 538, y: cy + 13, "text-anchor": "end", class: "svg-tiny" },
      `mean ${pRow.ours_mean_peak_pct.toFixed(2)}%`, svg);
  });

  $("ov-chart-host").appendChild(svg);

  // Bottom bar
  const bar = $("controls-bar");
  bar.innerHTML = "";
  const m = document.createElement("div");
  m.className = "meters";
  m.innerHTML = `
    <span class="meter"><span class="k">Task</span><span class="v">(a+b) mod 113</span></span>
    <span class="meter"><span class="k">Runs</span><span class="v">${s?.total_runs || 249}</span></span>
    <span class="meter"><span class="k">Verdict</span><span class="v accent">${s?.verdict || "verified"}</span></span>
  `;
  const goBtn = document.createElement("button");
  goBtn.type = "button";
  goBtn.className = "linkbtn";
  goBtn.textContent = "Start interactive walkthrough →";
  goBtn.addEventListener("click", () => setStep(1));
  const fine = document.createElement("span");
  fine.className = "fine";
  fine.textContent = "All curves are real runs (no simulation) · Keys 0–5 or ← →";
  bar.append(m, goBtn, fine);
}

// ------------------------------------------------------------------ Tab 1: Routing
function renderRouting() {
  const svg = $("stage-svg");
  svg.innerHTML = "";

  // Left: Token routing flow diagram
  const attModel = DATA.attention?.models?.[state.routeCond] || DATA.attention?.models?.ln_wd1;
  let weights = uniformWeights(3);
  let modeLabel = "Uniform attention · exact 1/3 per token";
  let subNote = "Scores are zeroed before softmax; learned positional embeddings still identify slots a, b, and =.";

  if (state.routeMode !== "uniform" && attModel) {
    if (state.routeMode === "avg") {
      weights = meanHeads(attModel.mean);
      modeLabel = `Learned attention · 4-head test-set mean (${SHORT_LABEL[state.routeCond]})`;
      subNote = "Measured from our trained P4 seed-2 model averaged over all 8,939 test pairs.";
    } else {
      const hi = Number(state.routeMode.slice(1));
      const pair = attModel.example_inputs?.[state.routePair] || [39, 69];
      weights = attModel.example_probs?.[state.routePair]?.[hi] || attModel.mean[hi];
      modeLabel = `Learned · Head ${hi + 1} on (${pair[0]} + ${pair[1]}) mod 113 = ${(pair[0] + pair[1]) % 113}`;
      subNote = "Individual heads route sharply and input-dependently across token positions.";
    }
  }

  el("text", { x: 18, y: 24, class: "svg-kicker" }, "TOKEN ROUTING AT THE '=' READOUT", svg);
  el("text", { x: 18, y: 46, class: "svg-label" }, modeLabel, svg);

  const qx = 342, qy = 96;
  const xs = [88, 215, 342], ty = 296;
  const pairTokens = state.routeMode.startsWith("h") && attModel?.example_inputs?.[state.routePair]
    ? [String(attModel.example_inputs[state.routePair][0]), String(attModel.example_inputs[state.routePair][1]), "="]
    : ["a", "b", "="];
  const slotNames = ["pos 0", "pos 1", "pos 2"];
  const lineColor = state.routeMode === "uniform" ? "var(--test)" : "var(--ink)";

  // Query header
  el("text", { x: qx, y: 74, "text-anchor": "middle", class: "svg-tiny" }, "readout query", svg);

  xs.forEach((x, i) => {
    const w = weights[i];
    const sw = 1.2 + 16 * w;
    const ctrlY1 = qy + 84, ctrlY2 = ty - 90;
    el("path", {
      d: `M${qx},${qy + 10} C${qx},${ctrlY1} ${x},${ctrlY2} ${x},${ty - 26}`,
      fill: "none",
      stroke: lineColor,
      "stroke-width": sw.toFixed(1),
      "stroke-linecap": "round",
      opacity: (0.22 + 0.72 * Math.min(1, w * 1.4)).toFixed(2),
    }, null, svg);

    // Weight label positioned cleanly along curve midpoint
    const lx = x === qx ? qx + 32 : (qx + x) / 2 - (i === 0 ? 18 : 10);
    const ly = 204 + (i === 1 ? 14 : 0);
    el("text", { x: lx, y: ly, "text-anchor": "middle", class: "svg-mono halo", "font-size": 14, "font-weight": 600, fill: lineColor },
      w.toFixed(2), svg);

    // Token pill (borderless warm tonal surface)
    el("rect", { x: x - 36, y: ty - 22, width: 72, height: 42, rx: 10, fill: "var(--surface)" }, null, svg);
    el("text", { x, y: ty + 5, "text-anchor": "middle", class: "svg-mono", "font-size": 17, "font-weight": 500, fill: "var(--ink)" },
      pairTokens[i], svg);
    el("text", { x, y: ty + 38, "text-anchor": "middle", class: "svg-tiny" }, slotNames[i], svg);
  });

  // Query node on top
  el("circle", { cx: qx, cy: qy, r: 10, fill: lineColor }, null, svg);
  el("text", { x: qx, y: qy + 4, "text-anchor": "middle", class: "svg-mono", "font-size": 11, "font-weight": 600, fill: "var(--bg)" }, "=", svg);

  // Clean annotation below diagram
  const noteLines = wrapText(subNote, 52);
  noteLines.forEach((ln, idx) => {
    el("text", { x: 18, y: 382 + idx * 18, class: "svg-tiny", "font-size": 11.5 }, ln, svg);
  });

  // Subtle vertical hairline divider
  el("line", { x1: 462, x2: 462, y1: 14, y2: 452, stroke: "var(--hairline)" }, null, svg);

  // Right: Matched control curves (Learned vs Uniform, 10 seeds, 0..20k)
  const L = 528, R = 1170, T = 56, B = 414;
  const sx = scaleLinear([0, HORIZON], [L, R]);
  const sy = scaleLinear([0, 1], [B, T]);

  el("text", { x: L, y: 24, class: "svg-kicker" }, `MATCHED CONTROL (C4) · ${SHORT_LABEL[state.routeCond].toUpperCase()} · 10 SEEDS`, svg);
  // Inline minimal legend at top right
  el("line", { x1: R - 208, x2: R - 188, y1: 20, y2: 20, stroke: "var(--test)", "stroke-width": 2.4 }, null, svg);
  el("text", { x: R - 182, y: 24, class: "svg-tiny", fill: "var(--test)" }, "uniform (P5)", svg);
  el("line", { x1: R - 96, x2: R - 76, y1: 20, y2: 20, stroke: "var(--ink)", "stroke-width": 1.8, opacity: 0.55 }, null, svg);
  el("text", { x: R - 70, y: 24, class: "svg-tiny" }, "learned (P4)", svg);

  drawAxes(svg, L, R, T, B, HORIZON, [0, 5000, 10000, 15000, 20000], "test accuracy");

  const learnedRuns = curvesFor(DATA.curves, state.routeCond, "learned");
  const uniformRuns = curvesFor(DATA.curves, state.routeCond, "uniform");

  for (const c of learnedRuns) {
    el("path", { d: pathFor(c.epoch, c.test, sx, sy, HORIZON), fill: "none", stroke: "var(--ink)", "stroke-width": 1.35, opacity: 0.34 }, null, svg);
  }
  for (const c of uniformRuns) {
    el("path", { d: pathFor(c.epoch, c.test, sx, sy, HORIZON), fill: "none", stroke: "var(--test)", "stroke-width": 1.5, opacity: 0.62 }, null, svg);
  }

  // Subtle direct takeaway callout inside open area of chart
  if (state.routeCond === "ln_wd1") {
    el("text", { x: sx(13500), y: sy(0.24), "text-anchor": "middle", class: "svg-tiny halo", fill: "var(--ink-soft)" },
      "learned attention: 0/10 reach 99% by 20k", svg);
  } else if (state.routeCond === "sphere_bounded_wd0") {
    el("text", { x: sx(10800), y: sy(0.86), "text-anchor": "middle", class: "svg-tiny halo", fill: "var(--ink-soft)" },
      "both reach 99% by ~2k–4k epochs (geometry alone prevents grokking)", svg);
  }

  // Bottom bar
  const bar = $("controls-bar");
  bar.innerHTML = "";

  bar.appendChild(makeSeg("Model", [
    ["ln_wd1", "LayerNorm"],
    ["sphere_bounded_wd0", "Sphere λ=0"],
    ["sphere_rawhead_wd1", "Sphere λ=1"],
  ], state.routeCond, (v) => { state.routeCond = v; render(); }));

  bar.appendChild(makeSeg("Routing", [
    ["uniform", "Uniform 1/3"],
    ["avg", "Learned avg"],
    ["h0", "H1"],
    ["h1", "H2"],
    ["h2", "H3"],
    ["h3", "H4"],
  ], state.routeMode, (v) => { state.routeMode = v; render(); }, true));

  if (state.routeMode.startsWith("h") && attModel?.example_inputs) {
    const pairOpts = attModel.example_inputs.map((p, i) => [String(i), `${p[0]}+${p[1]}`]);
    bar.appendChild(makeSeg("Pair", pairOpts, String(state.routePair), (v) => { state.routePair = Number(v); render(); }));
  }

  const c4 = DATA.summary?.c4?.[state.routeCond];
  const meters = document.createElement("div");
  meters.className = "meters";
  meters.innerHTML = c4
    ? `<span class="meter"><span class="k">Uniform faster</span><span class="v accent">${c4.uniform_earlier}/${c4.n_pairs}</span></span>
       <span class="meter"><span class="k">Learned censored</span><span class="v">${c4.learned_censored}/${c4.n_pairs}</span></span>`
    : "";
  bar.appendChild(meters);
}

// ------------------------------------------------------------------ Tab 2: The Delay
function renderDelay() {
  const svg = $("stage-svg");
  svg.innerHTML = "";

  const availAtt = attentionsFor(DATA.curves, state.delayCond);
  if (!availAtt.includes(state.delayAtt)) state.delayAtt = availAtt[0] || "uniform";

  const runs = curvesFor(DATA.curves, state.delayCond, state.delayAtt);
  const sel = runs.find((c) => c.seed === state.delaySeed) || runs[0];
  if (!sel) return;

  const L = 62, R = 1168, T = 56, B = 416;
  const xmax = state.delayZoom;
  const sx = scaleLinear([0, xmax], [L, R]);
  const sy = scaleLinear([0, 1], [B, T]);

  const ticks = xmax >= 20000 ? [0, 5000, 10000, 15000, 20000]
    : xmax >= 5000 ? [0, 1000, 2000, 3000, 4000, 5000]
      : [0, 250, 500, 750, 1000];

  el("text", { x: L, y: 22, class: "svg-kicker" },
    `${COND_LABEL[state.delayCond].toUpperCase()} · ${state.delayAtt.toUpperCase()} · ${state.delayCoarse ? "PAPER 1,000-EPOCH GRID" : "DENSE 5-EPOCH ALIGNED GRID"}`, svg);

  // Quiet top-right legend
  el("line", { x1: R - 160, x2: R - 140, y1: 18, y2: 18, stroke: "var(--train)", "stroke-width": 2 }, null, svg);
  el("text", { x: R - 134, y: 22, class: "svg-tiny" }, "train", svg);
  el("line", { x1: R - 76, x2: R - 56, y1: 18, y2: 18, stroke: "var(--test)", "stroke-width": 2.2 }, null, svg);
  el("text", { x: R - 50, y: 22, class: "svg-tiny", fill: "var(--test)" }, "test", svg);

  drawAxes(svg, L, R, T, B, xmax, ticks, "accuracy");

  const view = (c) => (state.delayCoarse ? coarse(c) : c);

  // Optional 10-seed background curves
  if (state.delayAll) {
    for (const c of runs) {
      if (c === sel) continue;
      const v = view(c);
      el("path", { d: pathFor(v.epoch, v.test, sx, sy, xmax), fill: "none", stroke: "var(--test)", "stroke-width": 1.1, opacity: 0.19 }, null, svg);
    }
  }

  // Marker lines + collision-free labels
  const rawMarks = [
    { key: "train_99", label: "Train 99%", color: "var(--train)", e: sel.markers.train_99 },
    { key: "onset", label: "Onset", color: "var(--ref)", e: sel.markers.onset },
    { key: "test_99", label: "Test 99%", color: "var(--test)", e: sel.markers.test_99 },
  ].filter((m) => m.e !== null && m.e !== undefined && m.e <= xmax)
    .map((m) => ({ ...m, x: sx(m.e) }));

  const spaced = spaceMarkerLabels(rawMarks, 86, L + 34, R - 34);
  for (const m of spaced) {
    el("line", { x1: m.x, x2: m.x, y1: T, y2: B, stroke: m.color, "stroke-dasharray": "3 4", "stroke-width": 1.15, opacity: 0.72 }, null, svg);
    el("text", { x: m.lx, y: T - 10, "text-anchor": "middle", class: "svg-tiny halo", fill: m.color, "font-weight": 500 },
      `${m.label} · ${m.e.toLocaleString("en-US")}`, svg);
  }

  // Focused train & test curves
  const v = view(sel);
  el("path", { d: pathFor(v.epoch, v.train, sx, sy, xmax), fill: "none", stroke: "var(--train)", "stroke-width": 1.85 }, null, svg);
  el("path", { d: pathFor(v.epoch, v.test, sx, sy, xmax), fill: "none", stroke: "var(--test)", "stroke-width": 2.15 }, null, svg);

  if (state.delayCoarse) {
    v.epoch.forEach((e, i) => {
      if (e > xmax) return;
      el("circle", { cx: sx(e), cy: sy(v.train[i]), r: 3.1, fill: "var(--bg)", stroke: "var(--train)", "stroke-width": 1.6 }, null, svg);
      el("circle", { cx: sx(e), cy: sy(v.test[i]), r: 3.3, fill: "var(--test)" }, null, svg);
    });
  }

  // Interactive hover/drag scrubber layer
  const scrubG = el("g", { class: "scrub-overlay" }, null, svg);
  const drawScrub = (ep) => {
    scrubG.innerHTML = "";
    if (ep === null) return;
    const pt = nearestPoint(v, ep, xmax);
    if (!pt) return;
    const x = sx(pt.epoch);
    const yTr = sy(pt.train);
    const yTe = sy(pt.test);
    el("line", { x1: x, x2: x, y1: T, y2: B, stroke: "var(--ink)", "stroke-width": 1, opacity: 0.35 }, null, scrubG);
    el("circle", { cx: x, cy: yTr, r: 4.2, fill: "var(--train)", stroke: "var(--bg)", "stroke-width": 1.5 }, null, scrubG);
    el("circle", { cx: x, cy: yTe, r: 4.5, fill: "var(--test)", stroke: "var(--bg)", "stroke-width": 1.5 }, null, scrubG);

    const anchor = x > R - 230 ? "end" : "start";
    const tx = anchor === "end" ? x - 12 : x + 12;
    el("text", { x: tx, y: T + 18, "text-anchor": anchor, class: "svg-mono halo", "font-size": 12, "font-weight": 500, fill: "var(--ink)" },
      `ep ${pt.epoch.toLocaleString("en-US")} · train ${(100 * pt.train).toFixed(1)}% · test ${(100 * pt.test).toFixed(1)}%`, scrubG);
  };
  drawScrub(state.scrubEpoch);

  const hit = el("rect", { x: L, y: T, width: R - L, height: B - T, fill: "transparent", class: "scrub-zone" }, null, svg);
  const updateFromPointer = (ev) => {
    const rect = svg.getBoundingClientRect();
    const px = ((ev.clientX - rect.left) / rect.width) * 1200;
    const ep = Math.max(0, Math.min(xmax, ((px - L) / (R - L)) * xmax));
    state.scrubEpoch = ep;
    drawScrub(ep);
  };
  hit.addEventListener("pointermove", updateFromPointer);
  hit.addEventListener("pointerdown", updateFromPointer);
  hit.addEventListener("pointerleave", () => { state.scrubEpoch = null; drawScrub(null); });

  // Bottom bar
  const bar = $("controls-bar");
  bar.innerHTML = "";

  bar.appendChild(makeSeg("Model", CONDITION_ORDER.map((c) => [c, SHORT_LABEL[c]]), state.delayCond, (val) => {
    state.delayCond = val;
    state.scrubEpoch = null;
    render();
  }));

  if (availAtt.length > 1) {
    bar.appendChild(makeSeg("Attn", availAtt.map((a) => [a, a]), state.delayAtt, (val) => {
      state.delayAtt = val;
      state.scrubEpoch = null;
      render();
    }));
  }

  // Seed slider
  const sWrap = document.createElement("span");
  sWrap.className = "ctrl-group";
  sWrap.innerHTML = `<span class="ctrl-label">Seed</span><span class="slider-wrap"><input id="delay-seed" type="range" min="1" max="10" value="${state.delaySeed}"><span class="slider-val">${state.delaySeed}</span></span>`;
  sWrap.querySelector("input").addEventListener("input", (e) => {
    state.delaySeed = Number(e.target.value);
    render();
  });
  bar.appendChild(sWrap);

  bar.appendChild(makeToggle("All 10", state.delayAll, () => { state.delayAll = !state.delayAll; render(); }));
  bar.appendChild(makeToggle("Paper 1k grid", state.delayCoarse, () => { state.delayCoarse = !state.delayCoarse; render(); }));

  bar.appendChild(makeSeg("Zoom", [["20000", "20k"], ["5000", "5k"], ["1000", "1k"]], String(state.delayZoom), (val) => {
    state.delayZoom = Number(val);
    state.scrubEpoch = null;
    render();
  }));

  const lag = sel.markers.onset !== null && sel.markers.train_99 !== null ? sel.markers.onset - sel.markers.train_99 : null;
  const meters = document.createElement("div");
  meters.className = "meters";
  meters.innerHTML = `
    <span class="meter"><span class="k">Onset−Tr99</span><span class="v ${lag !== null && lag > 0 ? "accent" : ""}">${lag === null ? "—" : (lag > 0 ? `+${lag.toLocaleString("en-US")}` : lag.toLocaleString("en-US"))}</span></span>
    <span class="meter"><span class="k">Max drop</span><span class="v ${sel.max_drawdown > 0.05 ? "accent" : ""}">${sel.max_drawdown == null ? "—" : `${(100 * sel.max_drawdown).toFixed(1)}%`}</span></span>
  `;
  bar.appendChild(meters);
}

// ------------------------------------------------------------------ Tab 3: Head x Decay
function renderFactorial() {
  const svg = $("stage-svg");
  svg.innerHTML = "";

  const cells = [
    { cid: "sphere_rawhead_wd1", r: 0, c: 0, title: "Raw head · λ = 1.0", tag: "authors' Table 3 code" },
    { cid: "sphere_bounded_wd1", r: 0, c: 1, title: "Normalized 10·cos · λ = 1.0", tag: "paper text · crashes mid-run" },
    { cid: "sphere_rawhead_wd0", r: 1, c: 0, title: "Raw head · λ = 0.0", tag: "fails without bounded head" },
    { cid: "sphere_bounded_wd0", r: 1, c: 1, title: "Normalized 10·cos · λ = 0.0", tag: "only stable 10/10 setup" },
  ];

  // Column headers
  el("text", { x: 325, y: 18, "text-anchor": "middle", class: "svg-kicker" }, "RAW LINEAR OUTPUT HEAD", svg);
  el("text", { x: 895, y: 18, "text-anchor": "middle", class: "svg-kicker" }, "NORMALIZED COSINE HEAD (10·COS)", svg);

  // Subtle cross hairlines separating quadrants
  el("line", { x1: 608, x2: 608, y1: 28, y2: 454, stroke: "var(--hairline)" }, null, svg);
  el("line", { x1: 30, x2: 1175, y1: 244, y2: 244, stroke: "var(--hairline)" }, null, svg);

  const tbl = DATA.summary?.c3?.table || {};

  for (const cell of cells) {
    const gx = cell.c === 0 ? 48 : 636;
    const gy = cell.r === 0 ? 34 : 258;
    const W = 526, H = 190;
    const isSel = state.cellCond === cell.cid;

    const g = el("g", { class: "cell-hit" }, null, svg);
    if (isSel) {
      el("rect", { x: gx - 14, y: gy - 6, width: W + 28, height: H + 18, rx: 12, fill: "var(--surface)" }, null, g);
    } else {
      el("rect", { x: gx - 14, y: gy - 6, width: W + 28, height: H + 18, rx: 12, fill: "transparent" }, null, g);
    }

    const st = tbl[cell.cid];
    const ddStr = st?.max_drawdown_after_test99_pct != null ? `max drop ${st.max_drawdown_after_test99_pct.toFixed(1)}%` : "—";
    const succStr = st ? `${st.success}/${st.n} at 100%` : "";

    el("text", { x: gx + 36, y: gy + 12, class: "svg-label", fill: isSel ? "var(--test)" : "var(--ink)" }, cell.title, g);
    el("text", { x: gx + W, y: gy + 12, "text-anchor": "end", class: "svg-tiny", fill: isSel ? "var(--ink)" : "var(--muted)" },
      `${succStr} · ${ddStr}`, g);

    const L = gx + 36, R = gx + W, T = gy + 26, B = gy + H - 20;
    const sx = scaleLinear([0, HORIZON], [L, R]);
    const sy = scaleLinear([0, 1], [B, T]);

    for (const yv of [0, 0.5, 1]) {
      const y = sy(yv);
      el("line", { x1: L, x2: R, y1: y, y2: y, class: "grid-line" }, null, g);
      el("text", { x: L - 6, y: y + 3, "text-anchor": "end", class: "svg-tiny" }, `${Math.round(yv * 100)}%`, g);
    }
    el("line", { x1: L, x2: R, y1: B, y2: B, class: "axis-line" }, null, g);
    for (const xv of [0, 10000, 20000]) {
      el("text", { x: sx(xv), y: B + 14, "text-anchor": xv === 20000 ? "end" : "middle", class: "svg-tiny" },
        xv === 0 ? "0" : `${xv / 1000}k`, g);
    }

    const runs = curvesFor(DATA.curves, cell.cid, "uniform");
    for (const r of runs) {
      const v = state.cellCoarse ? coarse(r) : r;
      const focus = r.seed === state.cellSeed;
      el("path", {
        d: pathFor(v.epoch, v.test, sx, sy, HORIZON),
        fill: "none",
        stroke: focus ? "var(--test)" : "var(--ink)",
        "stroke-width": focus ? 2.0 : 1.0,
        opacity: focus ? 0.95 : 0.22,
      }, null, g);
    }

    g.addEventListener("click", () => { state.cellCond = cell.cid; render(); });
  }

  // Bottom bar
  const bar = $("controls-bar");
  bar.innerHTML = "";

  bar.appendChild(makeSeg("Cell", [
    ["sphere_rawhead_wd1", "Raw λ=1"],
    ["sphere_bounded_wd1", "Norm λ=1"],
    ["sphere_rawhead_wd0", "Raw λ=0"],
    ["sphere_bounded_wd0", "Norm λ=0"],
  ], state.cellCond, (v) => { state.cellCond = v; render(); }, true));

  const sWrap = document.createElement("span");
  sWrap.className = "ctrl-group";
  sWrap.innerHTML = `<span class="ctrl-label">Highlight seed</span><span class="slider-wrap"><input type="range" min="1" max="10" value="${state.cellSeed}"><span class="slider-val">${state.cellSeed}</span></span>`;
  sWrap.querySelector("input").addEventListener("input", (e) => { state.cellSeed = Number(e.target.value); render(); });
  bar.appendChild(sWrap);

  bar.appendChild(makeToggle("Paper 1k grid", state.cellCoarse, () => { state.cellCoarse = !state.cellCoarse; render(); }));

  const st = tbl[state.cellCond];
  const meters = document.createElement("div");
  meters.className = "meters";
  if (st) {
    meters.innerHTML = `
      <span class="meter"><span class="k">Peak 100%</span><span class="v">${st.success}/${st.n}</span></span>
      <span class="meter"><span class="k">Mean final</span><span class="v">${st.mean_final_test_acc_pct.toFixed(2)}%</span></span>
      <span class="meter"><span class="k">Max drop</span><span class="v ${st.max_drawdown_after_test99_pct > 5 ? "accent" : ""}">${st.max_drawdown_after_test99_pct != null ? `${st.max_drawdown_after_test99_pct.toFixed(1)}%` : "—"}</span></span>
    `;
  }
  bar.appendChild(meters);
}

// ------------------------------------------------------------------ Tab 4: Scale (ext100k + P6 + P8)
function renderScale() {
  const svg = $("stage-svg");
  svg.innerHTML = "";

  // Left: ext100k LayerNorm learned-attention curves (0..100k)
  const L = 58, R = 696, T = 52, B = 414;
  const sx = scaleLinear([0, 100000], [L, R]);
  const sy = scaleLinear([0, 1], [B, T]);

  el("text", { x: L, y: 22, class: "svg-kicker" }, "LAYERNORM LEARNED ATTENTION · EXTENDED TO 100,000 EPOCHS", svg);
  drawAxes(svg, L, R, T, B, 100000, [0, 20000, 40000, 60000, 80000, 100000], "test accuracy");

  // Table 3 horizon hairline at 20k
  const x20 = sx(20000);
  el("line", { x1: x20, x2: x20, y1: T, y2: B, stroke: "var(--ref)", "stroke-dasharray": "4 4", "stroke-width": 1.3 }, null, svg);
  el("text", { x: x20 + 8, y: T + 14, class: "svg-tiny halo", fill: "var(--ref)" }, "Table 3 horizon (20k)", svg);

  for (const c of DATA.ext100k) {
    const focus = c.seed === state.extSeed;
    el("path", {
      d: pathFor(c.epoch, c.test, sx, sy, 100000),
      fill: "none",
      stroke: focus ? "var(--test)" : "var(--ink)",
      "stroke-width": focus ? 2.1 : 1.05,
      opacity: focus ? 0.95 : 0.18,
    }, null, svg);
  }

  const selExt = DATA.ext100k.find((c) => c.seed === state.extSeed);
  if (selExt && selExt.test_99) {
    const x99 = sx(selExt.test_99);
    el("circle", { cx: x99, cy: sy(0.99), r: 4.2, fill: "var(--test)", stroke: "var(--bg)", "stroke-width": 1.5 }, null, svg);
    el("text", { x: Math.min(R - 10, x99 + 10), y: sy(0.99) + 18, "text-anchor": x99 > R - 130 ? "end" : "start", class: "svg-tiny halo", fill: "var(--test)" },
      `seed ${selExt.seed}: Test-99 at ${selExt.test_99.toLocaleString("en-US")}`, svg);
  } else if (selExt) {
    el("text", { x: R - 8, y: sy(selExt.final) - 10, "text-anchor": "end", class: "svg-tiny halo", fill: "var(--test)" },
      `seed ${selExt.seed}: still ${(100 * selExt.final).toFixed(1)}% at 100k`, svg);
  }

  // Vertical hairline divider
  el("line", { x1: 734, x2: 734, y1: 14, y2: 452, stroke: "var(--hairline)" }, null, svg);

  // Right: P6 Extended Seeds + P8 CPU sensitivity forest plot
  const RL = 772, RR = 1170;
  const rx = scaleLinear([0, 1], [RL + 92, RR - 10]);

  el("text", { x: RL, y: 22, class: "svg-kicker" }, "EXTENDED SEEDS (P6) & CPU CHECK (P8)", svg);
  el("line", { x1: RL + 92, x2: RL + 92, y1: 42, y2: 46, stroke: "var(--ref)", "stroke-width": 2.4 }, null, svg);
  el("text", { x: RL + 100, y: 47, class: "svg-tiny" }, "paper benchmark (10 seeds)", svg);

  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    const x = rx(t);
    el("line", { x1: x, x2: x, y1: 66, y2: 398, class: "grid-line" }, null, svg);
    el("text", { x, y: 416, "text-anchor": "middle", class: "svg-tiny" }, `${Math.round(t * 100)}%`, svg);
  }
  el("line", { x1: rx(0), x2: rx(1), y1: 398, y2: 398, class: "axis-line" }, null, svg);

  const p6 = DATA.summary?.p6 || {};
  const p8 = DATA.summary?.p8_cpu;
  const blocks = [
    { cid: "ln_wd1", label: "LayerNorm", paper: 1.0, y: 98 },
    { cid: "sphere_rawhead_wd1", label: "Sphere λ=1", paper: 0.6, y: 204 },
    { cid: "sphere_bounded_wd0", label: "Sphere λ=0", paper: 1.0, y: 332 },
  ];

  for (const b of blocks) {
    const d = p6[b.cid];
    if (!d) continue;
    el("text", { x: RL, y: b.y - 12, class: "svg-label" }, b.label, svg);
    // Paper benchmark bar
    const px = rx(b.paper);
    const barBot = b.cid === "sphere_rawhead_wd1" && p8 ? b.y + 62 : b.y + 42;
    el("line", { x1: px, x2: px, y1: b.y - 6, y2: barBot, stroke: "var(--ref)", "stroke-width": 2.5, "stroke-linecap": "round" }, null, svg);

    const series = [
      { key: "seeds_1_10", tag: "s 1–10", dy: 4, col: "var(--ink)" },
      { key: "seeds_11_40", tag: "s 11–40", dy: 22, col: "var(--test)" },
      { key: "seeds_1_40", tag: "s 1–40", dy: 40, col: "var(--ink-soft)" },
    ];
    for (const sr of series) {
      const v = d[sr.key];
      if (!v?.n) continue;
      const yy = b.y + sr.dy;
      const [lo, hi] = v.clopper_pearson_95;
      el("text", { x: RL + 84, y: yy + 3, "text-anchor": "end", class: "svg-tiny" }, sr.tag, svg);
      el("line", { x1: rx(lo), x2: rx(hi), y1: yy, y2: yy, stroke: sr.col, "stroke-width": 1.5, opacity: 0.55 }, null, svg);
      el("circle", { cx: rx(v.rate), cy: yy, r: 3.8, fill: sr.col }, null, svg);
      el("text", { x: rx(hi) + 6 > RR ? rx(lo) - 6 : rx(hi) + 6, y: yy + 3, "text-anchor": rx(hi) + 6 > RR ? "end" : "start", class: "svg-tiny halo", fill: sr.col },
        `${v.success}/${v.n}`, svg);
    }

    // Add P8 CPU row under Sphere lambda=1
    if (b.cid === "sphere_rawhead_wd1" && p8) {
      const yy = b.y + 58;
      el("text", { x: RL + 84, y: yy + 3, "text-anchor": "end", class: "svg-tiny" }, "CPU (P8)", svg);
      el("circle", { cx: rx(p8.success_cpu / p8.n), cy: yy, r: 3.8, fill: "var(--bg)", stroke: "var(--ink)", "stroke-width": 1.8 }, null, svg);
      el("text", { x: rx(p8.success_cpu / p8.n) + 8, y: yy + 3, class: "svg-tiny" }, `${p8.success_cpu}/${p8.n} (${p8.mean_peak_cpu_pct.toFixed(1)}%)`, svg);
    }
  }

  // Bottom bar
  const bar = $("controls-bar");
  bar.innerHTML = "";
  const sWrap = document.createElement("span");
  sWrap.className = "ctrl-group";
  sWrap.innerHTML = `<span class="ctrl-label">Highlight 100k seed</span><span class="slider-wrap"><input type="range" min="1" max="10" value="${state.extSeed}"><span class="slider-val">${state.extSeed}</span></span>`;
  sWrap.querySelector("input").addEventListener("input", (e) => { state.extSeed = Number(e.target.value); render(); });
  bar.appendChild(sWrap);

  const meters = document.createElement("div");
  meters.className = "meters";
  if (selExt) {
    meters.innerHTML = `
      <span class="meter"><span class="k">Seed ${selExt.seed} Train-99</span><span class="v">${fmtEp(selExt.train_99)}</span></span>
      <span class="meter"><span class="k">Test-99</span><span class="v accent">${fmtEp(selExt.test_99)}</span></span>
      <span class="meter"><span class="k">Final</span><span class="v">${pct(selExt.final)}</span></span>
    `;
  }
  const fine = document.createElement("span");
  fine.className = "fine";
  fine.textContent = "P6 Clopper–Pearson 95% intervals · P8 CPU agrees with GPU on 9/10 seeds";
  bar.append(meters, fine);
}

// ------------------------------------------------------------------ Tab 5: Glossary
function renderGlossary() {
  const host = $("glossary-stage");
  host.innerHTML = "";

  const q = state.glQuery.trim().toLowerCase();
  const filtered = GLOSSARY.filter((item) => {
    if (state.glCat !== "All" && item.cat !== state.glCat) return false;
    if (!q) return true;
    return item.term.toLowerCase().includes(q) || item.def.toLowerCase().includes(q) || item.cat.toLowerCase().includes(q);
  });

  const cats = [...new Set(filtered.map((x) => x.cat))];
  host.classList.toggle("single-cat", cats.length <= 1);

  if (!filtered.length) {
    host.innerHTML = `<div class="gl-empty">No matching terms for “${state.glQuery}”.</div>`;
  } else {
    for (const cat of cats) {
      const items = filtered.filter((x) => x.cat === cat);
      const grp = document.createElement("div");
      grp.className = "gl-group";
      grp.innerHTML = `
        <div class="gl-group-head">
          <span class="gl-group-title">${cat}</span>
          <span class="gl-group-count">${items.length}</span>
        </div>
        <div class="gl-list">
          ${items.map((it) => `
            <div class="gl-item">
              <div class="gl-term ${it.accent ? "accent" : ""}">${it.term}</div>
              <div class="gl-def">${it.def}</div>
            </div>`).join("")}
        </div>
      `;
      host.appendChild(grp);
    }
  }

  // Bottom bar
  const bar = $("controls-bar");
  bar.innerHTML = "";
  bar.appendChild(makeSeg("Category", [
    ["All", "All"],
    ["Mechanism", "Mechanism"],
    ["Architecture", "Architecture"],
    ["Evaluation", "Evaluation"],
  ], state.glCat, (v) => { state.glCat = v; renderGlossary(); }));

  const inp = document.createElement("input");
  inp.type = "search";
  inp.className = "search-input";
  inp.placeholder = "Filter terms…";
  inp.value = state.glQuery;
  inp.addEventListener("input", (e) => {
    state.glQuery = e.target.value;
    // Re-render only list without destroying input focus
    const pos = e.target.selectionStart;
    renderGlossaryListOnly();
    inp.focus();
    if (pos !== null) inp.setSelectionRange(pos, pos);
  });
  bar.appendChild(inp);

  const fine = document.createElement("span");
  fine.className = "fine";
  fine.textContent = `${filtered.length} of ${GLOSSARY.length} concepts`;
  bar.appendChild(fine);
}

function renderGlossaryListOnly() {
  const host = $("glossary-stage");
  const q = state.glQuery.trim().toLowerCase();
  const filtered = GLOSSARY.filter((item) => {
    if (state.glCat !== "All" && item.cat !== state.glCat) return false;
    if (!q) return true;
    return item.term.toLowerCase().includes(q) || item.def.toLowerCase().includes(q) || item.cat.toLowerCase().includes(q);
  });
  host.innerHTML = "";
  const cats = [...new Set(filtered.map((x) => x.cat))];
  host.classList.toggle("single-cat", cats.length <= 1);
  if (!filtered.length) {
    host.innerHTML = `<div class="gl-empty">No matching terms for “${state.glQuery}”.</div>`;
  } else {
    for (const cat of cats) {
      const items = filtered.filter((x) => x.cat === cat);
      const grp = document.createElement("div");
      grp.className = "gl-group";
      grp.innerHTML = `
        <div class="gl-group-head"><span class="gl-group-title">${cat}</span><span class="gl-group-count">${items.length}</span></div>
        <div class="gl-list">${items.map((it) => `<div class="gl-item"><div class="gl-term ${it.accent ? "accent" : ""}">${it.term}</div><div class="gl-def">${it.def}</div></div>`).join("")}</div>`;
      host.appendChild(grp);
    }
  }
  const fine = $("controls-bar").querySelector(".fine");
  if (fine) fine.textContent = `${filtered.length} of ${GLOSSARY.length} concepts`;
}

// ------------------------------------------------------------------ Shared UI & SVG helpers
function drawAxes(svg, L, R, T, B, xmax, xticks, yLabel) {
  const sx = scaleLinear([0, xmax], [L, R]);
  const sy = scaleLinear([0, 1], [B, T]);
  for (const yv of [0, 0.25, 0.5, 0.75, 1]) {
    const y = sy(yv);
    el("line", { x1: L, x2: R, y1: y, y2: y, class: "grid-line" }, null, svg);
    el("text", { x: L - 10, y: y + 3.5, "text-anchor": "end", class: "svg-tiny" }, `${Math.round(yv * 100)}%`, svg);
  }
  el("line", { x1: L, x2: R, y1: B, y2: B, class: "axis-line" }, null, svg);
  for (const xv of xticks) {
    const x = sx(xv);
    el("line", { x1: x, x2: x, y1: B, y2: B + 4, class: "axis-line" }, null, svg);
    el("text", { x, y: B + 18, "text-anchor": xv === xmax ? "end" : "middle", class: "svg-tiny" },
      xv === 0 ? "0" : xv >= 1000 ? `${xv / 1000}k` : String(xv), svg);
  }
  el("text", { x: (L + R) / 2, y: B + 36, "text-anchor": "middle", class: "svg-tiny" }, "epochs", svg);
  if (yLabel) {
    el("text", { x: L - 42, y: (T + B) / 2, "text-anchor": "middle", transform: `rotate(-90 ${L - 42} ${(T + B) / 2})`, class: "svg-tiny" }, yLabel, svg);
  }
}

function makeSeg(label, options, current, onChange, accent = false) {
  const wrap = document.createElement("span");
  wrap.className = "ctrl-group";
  if (label) {
    const l = document.createElement("span");
    l.className = "ctrl-label";
    l.textContent = label;
    wrap.appendChild(l);
  }
  const seg = document.createElement("span");
  seg.className = "seg";
  for (const [val, txt] of options) {
    const b = document.createElement("button");
    b.type = "button";
    if (accent) b.className = "accent";
    b.textContent = txt;
    b.setAttribute("aria-pressed", String(val === current));
    b.addEventListener("click", () => onChange(val));
    seg.appendChild(b);
  }
  wrap.appendChild(seg);
  return wrap;
}

function makeToggle(text, active, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "toggle-chip";
  b.textContent = text;
  b.setAttribute("aria-pressed", String(active));
  b.addEventListener("click", onClick);
  return b;
}

function wrapText(str, maxChars) {
  const words = str.split(/\s+/);
  const lines = [];
  let cur = "";
  for (const w of words) {
    if ((cur + " " + w).trim().length > maxChars && cur) {
      lines.push(cur);
      cur = w;
    } else {
      cur = (cur + " " + w).trim();
    }
  }
  if (cur) lines.push(cur);
  return lines;
}

// ------------------------------------------------------------------ Master render & wiring
function render() {
  renderStory();
  const ov = $("overview-stage");
  const gl = $("glossary-stage");
  const svg = $("stage-svg");

  ov.classList.toggle("is-hidden", state.step !== 0);
  gl.classList.toggle("is-hidden", state.step !== 5);
  svg.classList.toggle("is-hidden", state.step === 0 || state.step === 5);

  if (state.step === 0) renderOverview();
  else if (state.step === 1) renderRouting();
  else if (state.step === 2) renderDelay();
  else if (state.step === 3) renderFactorial();
  else if (state.step === 4) renderScale();
  else renderGlossary();
}

function wireNav() {
  document.querySelectorAll(".tabs button").forEach((b) => {
    b.addEventListener("click", () => setStep(Number(b.dataset.step)));
  });
  window.addEventListener("keydown", (e) => {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
    if (e.key >= "0" && e.key <= "5") setStep(Number(e.key));
    else if (e.key === "ArrowRight") setStep((state.step + 1) % 6);
    else if (e.key === "ArrowLeft") setStep((state.step + 5) % 6);
  });
}

(async () => {
  wireNav();
  const qs = new URLSearchParams(window.location.search);
  const initStep = qs.get("step");
  if (initStep !== null && /^[0-5]$/.test(initStep)) state.step = Number(initStep);
  try {
    const [curves, summary] = await Promise.all([load("data/curves.json"), load("data/summary.json")]);
    DATA.curves = curves.curves;
    DATA.summary = summary;
  } catch (err) {
    $("story-title").textContent = "Could not load reproduction data";
    $("story-text").textContent = `${err.message}. Serve this folder over HTTP (python -m http.server 8000).`;
    return;
  }
  try { DATA.attention = await load("data/attention.json"); } catch { DATA.attention = null; }
  try { DATA.ext100k = (await load("data/ext100k.json")).curves || []; } catch { DATA.ext100k = []; }
  setStep(state.step);
})();
