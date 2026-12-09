/**
 * Unified single-screen SVG interactive controller for Diversity Curves (arXiv:2605.06466v2).
 *
 * Four narrative pills on one consistent dark technical canvas:
 *   0: Size Trap        — A1 (n=10), A2 (n=26), B (n=10) + uncoarsened Spread Function baseline
 *   1: Spread           — Editable 8-node graph + live Eq. (1) effective node weight decomposition
 *   2: Diversity Curve  — Live coarsening/upsampling morph (i=1..29) + R=3 curves + verified Table 1
 *   3: Expressivity     — Theorem 3 (House vs K_{2,3}) & Proposition 3 (1-WL blind) contraction decks
 */

import {
  FAMILY_META,
  FAMILY_PAIRS,
  MAX_CARDINALITY,
  VERIFIED_TABLE1,
  buildProposition3Example,
  buildSpreadPreset,
  buildTheorem3Example,
  canonicalEdges,
  sampleComparisonTriple,
  spreadDetails,
} from "./math.js";

const NS = "http://www.w3.org/2000/svg";
const svg = document.getElementById("stage-svg");
const overviewStage = document.getElementById("overview-stage");
const glossaryStage = document.getElementById("glossary-stage");
const storyTitle = document.getElementById("story-title");
const storyText = document.getElementById("story-text");
const controlsBar = document.getElementById("controls-bar");
const tabButtons = [...document.querySelectorAll(".tabs button")];

const GLOSSARY_GROUPS = [
  {
    id: "method",
    title: "Core Method & Math",
    accentClass: "gl-accent-method",
    items: [
      { term: "|G| = n", full: "Graph cardinality", def: "Number of vertices (nodes) in graph G; m = |E| is the number of edges." },
      { term: "Div(G)", full: "Spread (structural diversity)", def: "Effective number of distinct nodes: Σₓ 1 / Σᵧ exp(−d(x, y)) ∈ [1, n], using shortest-path distance d." },
      { term: "Div(t·G)", full: "Spread Function", def: "Spread computed on the uncoarsened graph while scaling distances by t ∈ [1, 5]; converges to n as t grows." },
      { term: "G / e", full: "Edge contraction", def: "Coarsening step that merges edge e = (u, v) into one supernode keeping all external neighbors (no self-loops or multi-edges)." },
      { term: "Upsampling", full: "Balanced node upsampling", def: "Growing a small graph to a target size by duplicating nodes in balanced random order, wired to the source node and its neighbors." },
      { term: "DivCurve(G)", full: "Diversity Curve", def: "Vector in ℝ^(n_max) recording mean spread at every cardinality i = 1…n_max, averaged over R = 3 random sequences." },
      { term: "L² norm", full: "Euclidean curve distance", def: "√(Σᵢ (aᵢ − bᵢ)²) used to measure dissimilarity between two diversity curves or vector embeddings." },
    ],
  },
  {
    id: "baselines",
    title: "Unsupervised Baselines (Table 1 & S.1)",
    accentClass: "gl-accent-base",
    items: [
      { term: "SP Kernel", full: "Shortest-Path Graph Kernel", def: "Graph kernel comparing histograms of shortest-path lengths between node pairs (strongest Table 1 baseline: 0.284)." },
      { term: "WL-OA", full: "Weisfeiler–Leman Optimal Assignment", def: "Graph kernel matching iterative neighborhood-color trees via optimal assignment (0.019 silhouette)." },
      { term: "NetLSD", full: "Network Laplacian Spectral Descriptor", def: "Spectral embedding summarizing the heat-kernel trace of the normalized graph Laplacian across timescales (0.055)." },
      { term: "FEATHER", full: "Random-Walk Characteristic Embedding", def: "Pools characteristic functions of node features weighted by random-walk transition probabilities (0.108)." },
      { term: "SpectralZoo", full: "Spectral Moment Estimator", def: "Approximates normalized Laplacian spectral moments via random-walk return counts (0.050)." },
      { term: "PH / VR", full: "Persistent Homology · Vietoris–Rips", def: "Topological embedding tracking connected components, loops, and voids across shortest-path clique filtrations (−0.010)." },
      { term: "TopER", full: "Topological Evolution Rate", def: "Tracks how node and edge counts evolve over graph sublevel filtrations (degree, curvature, closeness; −0.055)." },
    ],
  },
  {
    id: "models",
    title: "Graph Models & Datasets",
    accentClass: "gl-accent-model",
    items: [
      { term: "ER", full: "Erdős–Rényi random graph", def: "Every pair of nodes is independently joined by an edge with fixed probability p (p = 0.75 in Table 1)." },
      { term: "RP / RPG", full: "Random Partition Graph", def: "Nodes split into communities with high internal edge probability p_in = 0.9 and low external p_out = 0.1 (3 equal blocks)." },
      { term: "SBM", full: "Stochastic Block Model", def: "Community graph governed by a block-to-block probability matrix (4 blocks, p_in = 0.8, p_out = 0.05 in Table 1)." },
      { term: "RG", full: "Random Geometric Graph", def: "Nodes placed uniformly in the unit square [0, 1]² and connected whenever Euclidean distance ≤ r (r = 0.25)." },
      { term: "MANTRA", full: "Manifold Triangulations Assemblage", def: "Geometric benchmark of 2-manifold meshes (sphere, torus, Klein bottle, RP²); Hodge + shortest-path curves hit 99% (§4.5)." },
      { term: "TU Datasets", full: "ENZYMES / PROTEINS / MCF-7 / MOLT-4", def: "Molecular graph benchmarks used for two-sample permutation testing (§4.4) and large-dataset scalability (§D.9)." },
    ],
  },
  {
    id: "eval",
    title: "Evaluation & Expressivity Theory",
    accentClass: "gl-accent-eval",
    items: [
      { term: "Silhouette", full: "Silhouette Score", def: "Clustering quality in [−1, 1] comparing within-family distance vs. nearest other family; Table 1 averages 100 half-dataset resamples." },
      { term: "1-WL", full: "1-Weisfeiler–Leman Test", def: "Iterative neighborhood color-refinement test that upper-bounds the distinguishing power of standard message-passing GNNs." },
      { term: "BREC", full: "Beyond-WL Expressivity Benchmark", def: "400 pairs of 1-WL-indistinguishable graphs; single-edge diversity curves lift separation from 19.0% (spread) to 50.8%." },
      { term: "GNN", full: "Graph Neural Network", def: "Learnable neural architecture over graphs; often struggles to generalize when test graphs differ in size from training graphs." },
      { term: "CV / k-NN", full: "Cross-Validation & k-Nearest Neighbors", def: "Table 1 accuracy uses 10-fold stratified CV grouped by node count n with a k = 5 nearest-neighbor classifier." },
      { term: "PCA / MDS", full: "Principal Component Analysis / Multidimensional Scaling", def: "2D projections used to visualize curve vectors (PCA, Fig. 3) and kernel distance matrices (MDS, Table S.1)." },
    ],
  },
];

const COL = {
  bg: "#0d0e10",
  surface: "#141518",
  surfaceAlt: "#191b1f",
  chip: "#1e2025",
  border: "#282b31",
  borderSoft: "#1f2228",
  ink: "#e7e8eb",
  inkSoft: "#b6bac2",
  muted: "#828792",
  faint: "#3c4049",
  famA: "#6ea8a1",
  famA2: "#aacbc6",
  famB: "#c78374",
  amber: "#c9a66b",
  indigo: "#8d99be",
  danger: "#c47474",
};

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------

const state = {
  step: 0,

  // Pill 1 & 3 shared comparison triple
  pairId: "ER-RG",
  tripleSeed: 1,
  triple: null,
  hoverGraphKey: null, // "A1" | "A2" | "B" | null

  // Pill 2 editable spread graph
  presetName: "clusters",
  editGraph: buildSpreadPreset("clusters"),
  hoverNode: null,
  selectedNode: null, // click node u then node v to toggle edge (u, v)
  hoverEdge: null,

  // Pill 3 diversity curve playback
  cardinality: 16,
  playing: false,
  playDir: 1,
  playTimer: null,
  draggingScrub: false,

  // Pill 4 expressivity counterexamples
  expMode: "theorem3", // "theorem3" | "prop3"
  examples: {
    theorem3: buildTheorem3Example(),
    prop3: buildProposition3Example(),
  },
  leftEdgeIdx: 0,
  rightEdgeIdx: 4, // on House, edge 4 is a roof edge -> contracts to 4-cycle C4 (2.138 vs 2.020!)
  expPlaying: false,
  expTimer: null,

  // Glossary filter state
  glossaryCat: "all",
  glossaryQuery: "",
};

state.triple = sampleComparisonTriple(state.pairId, state.tripleSeed);

// ---------------------------------------------------------------------------
// SVG Helper Utilities
// ---------------------------------------------------------------------------

function el(tag, attrs = {}, parent = svg) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  if (parent) parent.appendChild(node);
  return node;
}

function addText(text, attrs = {}, parent = svg) {
  const t = el("text", attrs, parent);
  t.textContent = text;
  return t;
}

function mapPt(nd, box, pad = 24) {
  const cx = box.x + box.w / 2;
  const cy = box.y + box.h / 2;
  const rx = box.w / 2 - pad;
  const ry = box.h / 2 - pad;
  return [cx + nd.x * rx, cy + nd.y * ry];
}

function hopColor(d) {
  if (d === 0) return COL.amber;
  if (d === 1) return COL.famA;
  if (d === 2) return COL.indigo;
  if (Number.isFinite(d)) return COL.famB;
  return "#8b7f9e";
}

function stopPlayback() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  state.playing = false;
  if (state.expTimer) {
    clearInterval(state.expTimer);
    state.expTimer = null;
  }
  state.expPlaying = false;
}

// ---------------------------------------------------------------------------
// Story Copy (Concise, CS-undergrad accessible)
// ---------------------------------------------------------------------------

function updateStory() {
  const { pair, metrics } = state.triple;
  const famA = FAMILY_META[pair.a];
  const famB = FAMILY_META[pair.b];

  if (state.step === 0) {
    storyTitle.innerHTML = `Comparing graphs when their sizes don’t match`;
    storyText.innerHTML =
      `<b>Diversity Curves for Graph Representation Learning</b> (Limbeck et al., NeurIPS 2026) proposes a size-aware graph descriptor: ` +
      `resize every graph to the same sequence of node counts and track how structurally diverse it is at each scale. ` +
      `Without labels or training, this recovers the underlying graph family even when node counts vary by 3×.`;
  } else if (state.step === 1) {
    storyTitle.innerHTML = `Same shape, different size — <span class="hl-b">fooled by node count</span>`;
    storyText.innerHTML =
      `Two graphs from the <span class="hl-a">same family (${famA.short})</span> can differ wildly in size ` +
      `(<span class="hl-mono">n=10</span> vs <span class="hl-mono">n=26</span>). Size-sensitive descriptors — including the paper’s uncoarsened ` +
      `<b>Spread Function</b> <span class="hl-mono">Div(t·G)</span> — drift toward <span class="hl-mono">|G| = n</span>, pulling ` +
      `<span class="hl-a">A₁</span> closer to a different family <span class="hl-b">B (${famB.short})</span> of the same size than to its twin <span class="hl-a2">A₂</span>.`;
  } else if (state.step === 2) {
    storyTitle.innerHTML = `What is <span class="hl-amber">Spread</span>? Effective number of distinct nodes`;
    storyText.innerHTML =
      `To compare graphs geometrically, the paper measures <b>spread</b>: ` +
      `<span class="hl-mono">Div(G) = Σₓ 1 / Σᵧ exp(−d(x, y))</span> using shortest-path hops <span class="hl-mono">d(x, y)</span>. ` +
      `Tightly clustered nodes share weight and count for <b>less than 1</b>; distant or isolated nodes count near <b>1</b>. ` +
      `Click any edge to cut it, or click two nodes to wire them together.`;
  } else if (state.step === 3) {
    const ratio = metrics.curveDiff / Math.max(metrics.curveSame, 1e-6);
    storyTitle.innerHTML = `The fix: <span class="hl-a">align every graph</span> across sizes <span class="hl-mono">i = 1…29</span>`;
    storyText.innerHTML =
      `Instead of rescaling distances, a <b>Diversity Curve</b> evaluates every graph at the <b>same node counts</b>: ` +
      `larger graphs shrink via <b>edge contraction</b>, smaller graphs grow via <span class="hl-indigo">node upsampling</span>, averaged over 3 random paths. ` +
      `Now <span class="hl-a">A₁</span> and <span class="hl-a2">A₂</span> share one trajectory (<b>${ratio.toFixed(1)}×</b> closer to each other than to <span class="hl-b">B</span>).`;
  } else if (state.step === 4) {
    storyTitle.innerHTML = `Bonus: collapsing edges <span class="hl-indigo">increases expressivity</span>`;
    storyText.innerHTML =
      `Contracting edges does not just normalize size — the paper proves it adds discriminating power (<b>Theorem 3</b> &amp; <b>Prop. 3</b>). ` +
      `Two graphs with <b>identical spread</b> — even indistinguishable by <b>1-WL</b> — separate as soon as you average spread over all 1-edge contractions. ` +
      `Click any edge below to inspect its contraction.`;
  } else {
    storyTitle.innerHTML = `Glossary of terms, acronyms &amp; baselines`;
    storyText.innerHTML =
      `Quick reference for every graph model, unsupervised baseline, metric, and theoretical symbol referenced in the paper and across this explainer. ` +
      `Filter by category or type below to narrow the list.`;
  }
}

function renderGlossary() {
  const q = state.glossaryQuery.trim().toLowerCase();
  const activeGroups = GLOSSARY_GROUPS.filter(g => state.glossaryCat === "all" || g.id === state.glossaryCat)
    .map(g => ({
      ...g,
      items: g.items.filter(it =>
        !q ||
        it.term.toLowerCase().includes(q) ||
        it.full.toLowerCase().includes(q) ||
        it.def.toLowerCase().includes(q)
      ),
    }))
    .filter(g => g.items.length > 0);

  const isSingle = state.glossaryCat !== "all" || activeGroups.length === 1;
  glossaryStage.classList.toggle("single-cat", isSingle);

  if (activeGroups.length === 0) {
    glossaryStage.innerHTML = `<div class="gl-empty">No matching terms for “${state.glossaryQuery.replace(/</g, "&lt;")}”. Clear the filter to see all entries.</div>`;
    return;
  }

  glossaryStage.innerHTML = activeGroups
    .map(g => {
      const itemsHtml = g.items
        .map(it => `
          <div class="gl-item">
            <div class="gl-term"><span class="${g.accentClass}">${it.term}</span></div>
            <div class="gl-def"><span class="gl-full">${it.full}</span> — ${it.def}</div>
          </div>
        `)
        .join("");
      return `
        <div class="gl-group">
          <div class="gl-group-head">
            <span class="gl-group-title">${g.title}</span>
            <span class="gl-group-count">${g.items.length} term${g.items.length === 1 ? "" : "s"}</span>
          </div>
          <div class="gl-list">${itemsHtml}</div>
        </div>
      `;
    })
    .join("");
}

// ---------------------------------------------------------------------------
// PAGE 0 — Overview (Premise + Verified Results: Plain Language & Paper Terms)
// ---------------------------------------------------------------------------

function buildOverviewResultsChartSvg() {
  const rows = [
    ...VERIFIED_TABLE1,
    { name: "Spread Func (no coarse)", silh: 0.033, std: 0.019, paper: 0.033, highlight: false, baselineNote: true },
  ].sort((a, b) => b.silh - a.silh);
  const W = 520;
  const H = 252;
  const labelX = 4;
  const plotX0 = 176;
  const plotX1 = 426;
  const lo = -0.10;
  const hi = 0.48;
  const xOf = v => plotX0 + ((v - lo) / (hi - lo)) * (plotX1 - plotX0);

  const out = [];
  out.push(`<svg class="ov-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Table 1 Silhouette Score comparison across unsupervised methods">`);

  for (const tick of [0.0, 0.2, 0.4]) {
    const tx = xOf(tick).toFixed(1);
    const isZero = tick === 0.0;
    out.push(
      `<line x1="${tx}" x2="${tx}" y1="16" y2="${H - 22}" stroke="${isZero ? COL.faint : COL.borderSoft}" stroke-width="${isZero ? 1.2 : 1}" ${isZero ? "" : 'stroke-dasharray="2 4"'} />`
    );
    out.push(
      `<text x="${tx}" y="${H - 6}" text-anchor="middle" fill="${COL.muted}" font-family="var(--mono)" font-size="10">${tick.toFixed(1)}</text>`
    );
  }
  const fx = xOf(0.35).toFixed(1);
  out.push(`<line x1="${fx}" x2="${fx}" y1="16" y2="${H - 22}" stroke="${COL.amber}" stroke-width="1" stroke-dasharray="3 3" />`);
  out.push(`<text x="${fx}" y="10.5" text-anchor="middle" fill="${COL.amber}" font-family="var(--mono)" font-size="9.8">0.35 floor</text>`);

  const rowH = 23.5;
  const topPad = 20;
  rows.forEach((r, idx) => {
    const cy = topPad + idx * rowH + 8;
    const x0 = xOf(Math.min(0, r.silh));
    const x1 = xOf(Math.max(0, r.silh));
    const barColor = r.highlight ? COL.famA : (r.baselineNote ? COL.famB : (r.silh >= 0.2 ? COL.indigo : "#5b606c"));
    const labelColor = r.highlight ? COL.ink : (r.baselineNote ? COL.famB : COL.inkSoft);

    out.push(
      `<text x="${labelX}" y="${cy + 3.5}" fill="${labelColor}" font-family="var(--sans)" font-size="11.2" font-weight="${r.highlight ? 600 : 400}">${r.name}</text>`
    );
    out.push(`<rect x="${plotX0}" y="${cy - 4}" width="${plotX1 - plotX0}" height="8" rx="2" fill="#1a1c21" />`);
    out.push(`<rect x="${x0.toFixed(1)}" y="${cy - 4}" width="${Math.max(2, x1 - x0).toFixed(1)}" height="8" rx="2" fill="${barColor}" opacity="${r.highlight ? 0.95 : 0.82}" />`);

    const eLo = xOf(r.silh - r.std).toFixed(1);
    const eHi = xOf(r.silh + r.std).toFixed(1);
    out.push(`<line x1="${eLo}" x2="${eHi}" y1="${cy}" y2="${cy}" stroke="${COL.ink}" stroke-opacity="0.55" stroke-width="1.2" />`);
    out.push(
      `<text x="${W - 2}" y="${cy + 3.5}" text-anchor="end" fill="${r.highlight ? COL.famA2 : COL.muted}" font-family="var(--mono)" font-size="10.2" font-weight="${r.highlight ? 600 : 500}">${r.silh.toFixed(3)}±${r.std.toFixed(3)}</text>`
    );
  });

  out.push(`</svg>`);
  return out.join("");
}

function renderOverview() {
  overviewStage.innerHTML = `
    <div class="ov-card">
      <div class="ov-card-head">
        <span class="ov-card-title">Premise &amp; Core Method</span>
        <span class="ov-tag">Limbeck et al. · NeurIPS 2026</span>
      </div>
      <div class="ov-rows">
        <div class="ov-row">
          <div class="ov-row-label">
            <span>01 · The Problem</span>
            <button type="button" data-jump="1">Explore Size Trap →</button>
          </div>
          <div class="ov-dual">
            <div class="ov-col">
              <span class="ov-subtag">Intuition</span>
              <p>Two networks can share the same layout (e.g. tight communities) yet differ greatly in size. Most unsupervised tools get distracted by <b>node count</b> and group by size instead of shape.</p>
            </div>
            <div class="ov-col">
              <span class="ov-subtag">Paper (§1–§2)</span>
              <p>Graph kernels, spectral embeddings (NetLSD, SpectralZoo), random-walk features (FEATHER), and filtrations (TopER, PH) are <b>cardinality-sensitive</b> across varying <span class="hl-mono">|G| = n</span>.</p>
            </div>
          </div>
        </div>

        <div class="ov-row">
          <div class="ov-row-label">
            <span>02 · The Method</span>
            <button type="button" data-jump="3">Explore Diversity Curve →</button>
          </div>
          <div class="ov-dual">
            <div class="ov-col">
              <span class="ov-subtag">Intuition</span>
              <p>Resize every graph to the <b>same sizes</b> — merge edges to shrink large graphs, copy nodes to grow small ones — and measure how spread out the graph is at each size.</p>
            </div>
            <div class="ov-col">
              <span class="ov-subtag">Paper (§3.1, Alg. 1)</span>
              <p>Track shortest-path <b>spread</b> <span class="hl-mono">Div(G) = Σ 1/Σ exp(−d)</span> across <span class="hl-mono">i = 1…n_max</span> via edge contraction &amp; node upsampling (<span class="hl-mono">R = 3</span> repeats).</p>
            </div>
          </div>
        </div>

        <div class="ov-row">
          <div class="ov-row-label">
            <span>03 · Expressivity Bonus</span>
            <button type="button" data-jump="4">Explore Expressivity →</button>
          </div>
          <div class="ov-dual">
            <div class="ov-col">
              <span class="ov-subtag">Intuition</span>
              <p>Simplifying a graph doesn’t just remove size bias — watching <b>how</b> its diversity changes as edges collapse reveals structure invisible in the uncoarsened graph.</p>
            </div>
            <div class="ov-col">
              <span class="ov-subtag">Paper (§3.2, §4.6)</span>
              <p>Edge-contraction curves are strictly more expressive than spread (<b>Thm. 3</b>) and separate <b>1-WL-blind</b> pairs (<b>Prop. 3</b>; BREC rises <span class="hl-mono">19.0% → 50.8%</span>).</p>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div class="ov-card">
      <div class="ov-card-head">
        <span class="ov-card-title">Central Result (Table 1) · Silhouette on 240 Graphs</span>
        <span class="ov-tag ov-tag-ok">VERIFIED · 10/10 SEEDS</span>
      </div>
      <div class="ov-chart-wrap">
        ${buildOverviewResultsChartSvg()}
      </div>
      <div class="ov-takeaway">
        <div class="ov-metric-box">
          <span class="ov-subtag">What the numbers mean</span>
          <p>Across 240 graphs (10–29 nodes, 4 families: ER, RP, SBM, RG), Diversity Curves separate the true families <b>1.5× more cleanly</b> than the best kernel baseline and <b>~13× better</b> than uncoarsened spread.</p>
        </div>
        <div class="ov-metric-box">
          <span class="ov-subtag">Paper claim &amp; reproduction</span>
          <p>Paper reports <b>0.42 ± 0.03</b> (S.1: <b>0.423 ± 0.034</b>) vs. <b>0.28 ± 0.04</b> SP-Kernel. Our Docker run matched all 8 rows to 3 decimals, and <b>10/10</b> fresh regenerated datasets passed (<span class="hl-mono">0.462 ± 0.019</span>, all ≥ 0.35).</p>
        </div>
      </div>
    </div>
  `;

  overviewStage.querySelectorAll("button[data-jump]").forEach(btn => {
    btn.addEventListener("click", () => goToStep(Number(btn.dataset.jump)));
  });
}

// ---------------------------------------------------------------------------
// Reusable Mini Graph Renderer
// ---------------------------------------------------------------------------

function drawGraphInBox(G, box, opts = {}) {
  const {
    nodeColor = COL.famA,
    edgeColor = COL.famA,
    edgeOpacity = 0.28,
    nodeRadius = 5.0,
    pad = 22,
    highlightDimmed = false,
    showMass = false,
  } = opts;

  const group = el("g", { opacity: highlightDimmed ? 0.32 : 1 });
  const coords = G.nodes.map(nd => mapPt(nd, box, pad));

  // Edges
  for (const [u, v] of G.edges) {
    const [x1, y1] = coords[u];
    const [x2, y2] = coords[v];
    el("line", {
      x1, y1, x2, y2,
      stroke: edgeColor,
      "stroke-opacity": edgeOpacity,
      "stroke-width": G.edges.length > 90 ? 0.85 : 1.25,
      class: "g-edge",
    }, group);
  }

  // Nodes
  for (let i = 0; i < G.n; i++) {
    const nd = G.nodes[i];
    const [cx, cy] = coords[i];
    const mass = nd.mass || 1;
    const r = showMass ? nodeRadius + Math.min(6.5, (Math.sqrt(mass) - 1) * 3.0) : nodeRadius;
    const isClone = Boolean(nd.isClone);
    const isFresh = Boolean(nd.justMerged || nd.justAdded);

    if (isFresh) {
      el("circle", {
        cx, cy, r: r + 4.5,
        fill: "none",
        stroke: nd.justAdded ? COL.indigo : COL.amber,
        "stroke-width": 1.4,
        "stroke-opacity": 0.78,
      }, group);
    }

    el("circle", {
      cx, cy, r,
      fill: isClone ? COL.bg : nodeColor,
      stroke: isClone ? COL.indigo : COL.bg,
      "stroke-width": isClone ? 2.0 : 1.2,
      class: "g-node",
    }, group);

    if (showMass && mass > 1 && r >= 7) {
      addText(String(mass), {
        x: cx,
        y: cy + 3.4,
        "text-anchor": "middle",
        fill: COL.bg,
        "font-family": "var(--mono)",
        "font-size": "9.5px",
        "font-weight": "700",
      }, group);
    }
  }
  return group;
}

// ---------------------------------------------------------------------------
// PILL 1 — Size Trap (Graphs + Table S.1 Spread Function Baseline)
// ---------------------------------------------------------------------------

function renderSizeTrap() {
  const { pair, gA1, gA2, gB, sfA1, sfA2, sfB, metrics } = state.triple;
  const famA = FAMILY_META[pair.a];
  const famB = FAMILY_META[pair.b];

  const cards = [
    {
      key: "A1",
      G: gA1,
      x: 16,
      w: 368,
      title: `A₁ · ${famA.short} (n = ${gA1.n})`,
      badge: `reference · ${gA1.edges.length} edges`,
      color: COL.famA,
      sf: sfA1,
    },
    {
      key: "A2",
      G: gA2,
      x: 416,
      w: 368,
      title: `A₂ · ${famA.short} (n = ${gA2.n})`,
      badge: `same family · 2.6× larger`,
      color: COL.famA2,
      sf: sfA2,
    },
    {
      key: "B",
      G: gB,
      x: 816,
      w: 368,
      title: `B · ${famB.short} (n = ${gB.n})`,
      badge: `different family · same size`,
      color: COL.famB,
      sf: sfB,
    },
  ];

  // Top 3 graph cards
  for (const c of cards) {
    const isHover = state.hoverGraphKey === c.key;
    const dimmed = state.hoverGraphKey !== null && !isHover;
    const cardG = el("g", { style: "cursor:pointer" });
    el("rect", {
      x: c.x, y: 6, width: c.w, height: 214, rx: 4,
      class: "panel",
      stroke: isHover ? c.color : COL.border,
      "stroke-width": isHover ? 1.4 : 1,
    }, cardG);

    // Header strip
    el("rect", { x: c.x + 14, y: 21, width: 8, height: 8, rx: 1.5, fill: c.color }, cardG);
    addText(c.title, { x: c.x + 29, y: 29, class: "svg-label" }, cardG);
    addText(c.badge, { x: c.x + c.w - 14, y: 29, "text-anchor": "end", class: "svg-tiny" }, cardG);

    drawGraphInBox(c.G, { x: c.x + 10, y: 40, w: c.w - 20, h: 170 }, {
      nodeColor: c.color,
      edgeColor: c.color,
      edgeOpacity: c.G.n > 18 ? 0.17 : 0.30,
      nodeRadius: c.G.n > 18 ? 4.2 : 5.4,
      pad: 18,
      highlightDimmed: dimmed,
    });

    cardG.addEventListener("mouseenter", () => {
      state.hoverGraphKey = c.key;
      renderStage();
    });
    cardG.addEventListener("mouseleave", () => {
      state.hoverGraphKey = null;
      renderStage();
    });
  }

  // Bottom Left: Exact Table S.1 Spread Function Chart (t in [1, 5])
  const chartBox = { x: 16, y: 236, w: 834, h: 226 };
  el("rect", { x: chartBox.x, y: chartBox.y, width: chartBox.w, height: chartBox.h, rx: 4, class: "panel" });
  addText("Uncoarsened Spread Function  Div(t·G)  (Paper Table S.1 baseline · Silhouette = 0.033)", {
    x: chartBox.x + 16, y: chartBox.y + 24, class: "svg-label",
  });

  const plot = { x0: chartBox.x + 56, x1: chartBox.x + chartBox.w - 115, y0: chartBox.y + 42, y1: chartBox.y + chartBox.h - 32 };
  const yMax = 28;
  const xOfT = t => plot.x0 + ((t - 1) / 4) * (plot.x1 - plot.x0);
  const yOfV = v => plot.y1 - (v / yMax) * (plot.y1 - plot.y0);

  // Grid lines & asymptotes at n=10 and n=26
  for (const v of [0, 10, 20, 26]) {
    const y = yOfV(v);
    el("line", {
      x1: plot.x0, x2: plot.x1, y1: y, y2: y,
      class: v === 0 ? "axis-line" : "grid-line",
      stroke: v === 10 || v === 26 ? "#333740" : undefined,
    });
    addText(String(v), { x: plot.x0 - 10, y: y + 4, "text-anchor": "end", class: "svg-tiny" });
  }
  // Asymptote callouts
  addText("→ n = 26", { x: plot.x1 + 10, y: yOfV(26) + 4, class: "svg-tiny", fill: COL.famA2 });
  addText("→ n = 10", { x: plot.x1 + 10, y: yOfV(10) + 4, class: "svg-tiny", fill: COL.muted });

  // X ticks t = 1..5
  for (const t of [1, 2, 3, 4, 5]) {
    const x = xOfT(t);
    el("line", { x1: x, x2: x, y1: plot.y1, y2: plot.y1 + 5, class: "axis-line" });
    addText(`t=${t}`, { x, y: plot.y1 + 19, "text-anchor": "middle", class: "svg-tiny" });
  }

  // Curves
  const series = [
    { key: "A2", sf: sfA2, color: COL.famA2, dash: "6 4", label: `A₂ (${famA.short}, 26)` },
    { key: "B",  sf: sfB,  color: COL.famB,  dash: null,  label: `B (${famB.short}, 10)` },
    { key: "A1", sf: sfA1, color: COL.famA,  dash: null,  label: `A₁ (${famA.short}, 10)` },
  ];

  for (const s of series) {
    const isH = state.hoverGraphKey === s.key;
    const dim = state.hoverGraphKey !== null && !isH;
    const dPath = s.sf.ts
      .map((t, idx) => `${idx === 0 ? "M" : "L"}${xOfT(t).toFixed(1)},${yOfV(s.sf.values[idx]).toFixed(1)}`)
      .join(" ");
    el("path", {
      d: dPath,
      fill: "none",
      stroke: s.color,
      "stroke-width": isH ? 3.0 : 2.2,
      "stroke-dasharray": s.dash || undefined,
      opacity: dim ? 0.25 : 0.95,
    });
    const lastV = s.sf.values[s.sf.values.length - 1];
    el("circle", { cx: xOfT(5), cy: yOfV(lastV), r: 3.8, fill: s.color, opacity: dim ? 0.25 : 1 });
  }

  // Subtle bracket showing A1 & B trapped together near n=10
  const yA1End = yOfV(sfA1.values[sfA1.values.length - 1]);
  const yBEnd = yOfV(sfB.values[sfB.values.length - 1]);
  const yA2End = yOfV(sfA2.values[sfA2.values.length - 1]);
  addText(`A₂ → ${sfA2.values[19].toFixed(1)}`, {
    x: plot.x1 - 6, y: yA2End - 9, "text-anchor": "end", class: "svg-tiny", fill: COL.famA2,
  });
  addText(`A₁ (${sfA1.values[19].toFixed(1)}) & B (${sfB.values[19].toFixed(1)}) crowd near 10`, {
    x: plot.x1 - 6, y: Math.max(yA1End, yBEnd) + 18, "text-anchor": "end", class: "svg-tiny", fill: COL.famB,
  });

  // Bottom Right: Pairwise Distance Bar Verdict
  const boxR = { x: 868, y: 236, w: 316, h: 226 };
  el("rect", { x: boxR.x, y: boxR.y, width: boxR.w, height: boxR.h, rx: 4, class: "panel" });
  addText("L² Distance Between Curves", { x: boxR.x + 16, y: boxR.y + 24, class: "svg-label" });

  // Warning tag
  el("rect", {
    x: boxR.x + 16, y: boxR.y + 38, width: 122, height: 22, rx: 3,
    fill: "rgba(196, 116, 116, 0.12)", stroke: "rgba(196, 116, 116, 0.5)",
  });
  addText("✗ FOOLED BY SIZE", {
    x: boxR.x + 77, y: boxR.y + 53, "text-anchor": "middle",
    fill: COL.danger, "font-family": "var(--mono)", "font-size": "10.5px", "font-weight": "600",
  });

  const maxD = Math.max(metrics.sfSame, metrics.sfDiff, 1);
  const barW = boxR.w - 36;
  const rows = [
    {
      label: `Different family, same size  d(A₁, B)`,
      val: metrics.sfDiff,
      color: COL.famB,
      y: boxR.y + 92,
      note: "looks closer (wrong)",
    },
    {
      label: `Same family, diff size  d(A₁, A₂)`,
      val: metrics.sfSame,
      color: COL.famA,
      y: boxR.y + 154,
      note: `${(metrics.sfSame / Math.max(metrics.sfDiff, 1e-6)).toFixed(1)}× farther apart`,
    },
  ];

  for (const r of rows) {
    addText(r.label, { x: boxR.x + 16, y: r.y, class: "svg-tiny", fill: COL.inkSoft });
    el("rect", { x: boxR.x + 16, y: r.y + 8, width: barW, height: 10, rx: 2, fill: COL.chip });
    el("rect", {
      x: boxR.x + 16, y: r.y + 8,
      width: Math.max(6, (r.val / maxD) * barW), height: 10, rx: 2,
      fill: r.color, opacity: 0.9,
    });
    addText(`${r.val.toFixed(1)}`, {
      x: boxR.x + 16, y: r.y + 32, class: "svg-mono", fill: r.color, "font-size": "13px", "font-weight": "600",
    });
    addText(r.note, { x: boxR.x + boxR.w - 16, y: r.y + 32, "text-anchor": "end", class: "svg-tiny" });
  }
}

// ---------------------------------------------------------------------------
// PILL 2 — Spread (Interactive Editable Graph + Per-Node Weight Anatomy)
// ---------------------------------------------------------------------------

function toggleEdgeOnEditGraph(u, v) {
  if (u === v) return;
  const a = Math.min(u, v);
  const b = Math.max(u, v);
  const exists = state.editGraph.edges.some(([x, y]) => x === a && y === b);
  let nextEdges;
  if (exists) {
    nextEdges = state.editGraph.edges.filter(([x, y]) => !(x === a && y === b));
  } else {
    nextEdges = [...state.editGraph.edges, [a, b]];
  }
  state.editGraph = {
    ...state.editGraph,
    edges: canonicalEdges(state.editGraph.n, nextEdges),
  };
}

function renderSpreadScene() {
  const G = state.editGraph;
  const det = spreadDetails(G, 1.0);
  const focus = state.hoverNode !== null ? state.hoverNode : (state.selectedNode !== null ? state.selectedNode : 0);
  const focusDists = det.dist[focus];

  // Left Panel: Interactive Editable Graph
  const leftBox = { x: 16, y: 8, w: 660, h: 452 };
  el("rect", { x: leftBox.x, y: leftBox.y, width: leftBox.w, height: leftBox.h, rx: 4, class: "panel" });
  addText("Interactive Graph (n = 8)", { x: leftBox.x + 18, y: leftBox.y + 26, class: "svg-label" });
  const editHint = state.selectedNode !== null
    ? `Selected v${state.selectedNode} — click another node to toggle an edge (or click v${state.selectedNode} to cancel)`
    : "Hover a node to inspect hops · Click an edge to cut · Click two nodes to connect";
  addText(editHint, {
    x: leftBox.x + 18, y: leftBox.y + leftBox.h - 14,
    class: "svg-tiny",
    fill: state.selectedNode !== null ? COL.amber : COL.muted,
  });

  // Distance color legend top-right of left box
  const legendItems = [
    { label: "d=0", col: hopColor(0) },
    { label: "d=1", col: hopColor(1) },
    { label: "d=2", col: hopColor(2) },
    { label: "d≥3", col: hopColor(3) },
    { label: "d=∞", col: hopColor(Infinity) },
  ];
  legendItems.forEach((it, idx) => {
    const lx = leftBox.x + leftBox.w - 285 + idx * 55;
    el("rect", { x: lx - 3.5, y: leftBox.y + 18.5, width: 7, height: 7, rx: 1.5, fill: it.col });
    addText(it.label, { x: lx + 8, y: leftBox.y + 26, class: "svg-tiny" });
  });

  const graphArea = { x: leftBox.x + 28, y: leftBox.y + 42, w: leftBox.w - 56, h: leftBox.h - 76 };
  const coords = G.nodes.map(nd => mapPt(nd, graphArea, 34));

  // Draw edges with pure CSS hover + reliable click-to-remove (no DOM rebuild on hover)
  G.edges.forEach(([u, v]) => {
    const [x1, y1] = coords[u];
    const [x2, y2] = coords[v];
    const incident = u === focus || v === focus;
    const eg = el("g", { class: "g-edge-interactive" });
    el("line", {
      x1, y1, x2, y2,
      stroke: incident ? COL.famA : "#505664",
      "stroke-width": incident ? 2.3 : 1.6,
      "stroke-opacity": incident ? 0.78 : 0.48,
      class: "g-edge g-edge-vis",
    }, eg);
    el("line", { x1, y1, x2, y2, class: "g-edge-hit" }, eg);
    eg.addEventListener("click", () => {
      state.selectedNode = null;
      toggleEdgeOnEditGraph(u, v);
      render();
    });
  });

  // Draw interactive nodes
  for (let i = 0; i < G.n; i++) {
    const [cx, cy] = coords[i];
    const d = focusDists[i];
    const col = hopColor(d);
    const isSel = state.selectedNode === i;
    const isFocus = focus === i;
    const ng = el("g", { class: "g-node-interactive" });

    if (isSel || isFocus) {
      el("circle", {
        cx, cy, r: isSel ? 23 : 20,
        fill: "none",
        stroke: isSel ? COL.amber : col,
        "stroke-width": isSel ? 2.0 : 1.3,
        "stroke-dasharray": isSel ? "4 3" : undefined,
        opacity: 0.8,
      }, ng);
    }

    el("circle", {
      cx, cy, r: 15,
      fill: COL.surface,
      stroke: col,
      "stroke-width": isFocus ? 2.8 : 2.1,
    }, ng);

    addText(`v${i}`, {
      x: cx, y: cy + 4.5,
      "text-anchor": "middle",
      fill: col,
      "font-family": "var(--mono)",
      "font-size": "12px",
      "font-weight": "600",
    }, ng);

    // Subtle distance tag with dark halo so it reads crisply over edges
    const dStr = i === focus ? "focus" : (Number.isFinite(d) ? `d=${d}` : "d=∞");
    addText(dStr, {
      x: cx, y: cy + 28,
      "text-anchor": "middle",
      class: "svg-tiny node-tag",
      fill: i === focus ? COL.amber : COL.muted,
    }, ng);

    ng.addEventListener("mouseenter", () => {
      if (state.hoverNode !== i) {
        state.hoverNode = i;
        renderStage();
      }
    });
    ng.addEventListener("mouseleave", () => {
      if (state.hoverNode === i) {
        state.hoverNode = null;
        renderStage();
      }
    });
    ng.addEventListener("pointerdown", ev => {
      ev.preventDefault();
      if (state.selectedNode === null) {
        state.selectedNode = i;
      } else if (state.selectedNode === i) {
        state.selectedNode = null;
      } else {
        toggleEdgeOnEditGraph(state.selectedNode, i);
        state.selectedNode = null;
      }
      render();
    });
  }

  // Right Panel: Live Eq. (1) Spread Decomposition
  const rightBox = { x: 696, y: 8, w: 488, h: 452 };
  el("rect", { x: rightBox.x, y: rightBox.y, width: rightBox.w, height: rightBox.h, rx: 4, class: "panel" });

  // 1. Total Spread Gauge
  addText("Total Structural Diversity (Spread)", { x: rightBox.x + 18, y: rightBox.y + 26, class: "svg-label" });
  addText(`${det.spread.toFixed(2)} / ${G.n}.00`, {
    x: rightBox.x + rightBox.w - 18, y: rightBox.y + 28,
    "text-anchor": "end", class: "svg-mono", fill: COL.amber, "font-size": "19px", "font-weight": "600",
  });

  const gaugeX = rightBox.x + 18;
  const gaugeW = rightBox.w - 36;
  const gaugeY = rightBox.y + 42;
  el("rect", { x: gaugeX, y: gaugeY, width: gaugeW, height: 8, rx: 2, fill: COL.chip });
  el("rect", {
    x: gaugeX, y: gaugeY, width: Math.max(8, (det.spread / G.n) * gaugeW), height: 8, rx: 2,
    fill: COL.amber,
  });
  addText("1.0 (collapsed)", { x: gaugeX, y: gaugeY + 22, class: "svg-tiny" });
  addText(`n = ${G.n}.0 (all isolated)`, { x: gaugeX + gaugeW, y: gaugeY + 22, "text-anchor": "end", class: "svg-tiny" });

  // 2. Per-node effective weights w(x)
  el("line", { x1: rightBox.x + 18, x2: rightBox.x + rightBox.w - 18, y1: rightBox.y + 80, y2: rightBox.y + 80, class: "axis-line" });
  addText("Per-node effective weight  w(x) = 1 / Σ exp(−d(x, y))", { x: rightBox.x + 18, y: rightBox.y + 102, class: "svg-sub", fill: COL.inkSoft });

  const barX = rightBox.x + 56;
  const maxBarW = 240;
  for (let i = 0; i < G.n; i++) {
    const w = det.weights[i];
    const rowY = rightBox.y + 120 + i * 28;
    const isFoc = i === focus;
    const rowG = el("g", { style: "cursor:pointer" });

    if (isFoc) {
      el("rect", {
        x: rightBox.x + 12, y: rowY - 12, width: rightBox.w - 24, height: 24, rx: 3,
        fill: "rgba(201, 166, 107, 0.09)", stroke: "rgba(201, 166, 107, 0.35)",
      }, rowG);
    }

    addText(`v${i}`, {
      x: rightBox.x + 22, y: rowY + 4,
      class: "svg-mono", fill: isFoc ? COL.amber : COL.muted, "font-size": "12px", "font-weight": "600",
    }, rowG);

    el("rect", { x: barX, y: rowY - 4, width: maxBarW, height: 8, rx: 2, fill: COL.chip }, rowG);
    el("rect", {
      x: barX, y: rowY - 4, width: Math.max(4, w * maxBarW), height: 8, rx: 2,
      fill: isFoc ? COL.amber : hopColor(focusDists[i]),
      opacity: isFoc ? 0.95 : 0.78,
    }, rowG);

    addText(w.toFixed(3), {
      x: barX + maxBarW + 12, y: rowY + 4,
      class: "svg-mono", fill: isFoc ? COL.ink : COL.inkSoft, "font-size": "12px", "font-weight": "600",
    }, rowG);

    const role = w >= 0.999 ? "isolated" : (w >= 0.55 ? "distinct" : (w >= 0.38 ? "moderate" : "crowded"));
    addText(role, {
      x: rightBox.x + rightBox.w - 18, y: rowY + 4,
      "text-anchor": "end", class: "svg-tiny",
    }, rowG);

    rowG.addEventListener("mouseenter", () => {
      if (state.hoverNode !== i) {
        state.hoverNode = i;
        renderStage();
      }
    });
    rowG.addEventListener("mouseleave", () => {
      if (state.hoverNode === i) {
        state.hoverNode = null;
        renderStage();
      }
    });
  }

  // 3. Exact Formula Box for Focused Node
  const formY = rightBox.y + 356;
  el("rect", {
    x: rightBox.x + 16, y: formY, width: rightBox.w - 32, height: 80, rx: 4,
    fill: COL.surfaceAlt, stroke: COL.border,
  });

  // Count distances from `focus`
  const counts = new Map();
  let infCount = 0;
  for (let j = 0; j < G.n; j++) {
    const d = focusDists[j];
    if (!Number.isFinite(d)) infCount++;
    else counts.set(d, (counts.get(d) || 0) + 1);
  }
  const terms = [...counts.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([d, cnt]) => (d === 0 ? "1" : `${cnt}·e⁻${d}`));
  if (infCount > 0) terms.push(`${infCount}·0`);

  addText(`Focused node v${focus}  →  effective weight w(v${focus}) = ${det.weights[focus].toFixed(3)}`, {
    x: rightBox.x + 28, y: formY + 24, class: "svg-sub", fill: COL.amber,
  });
  addText(`= 1 / ( ${terms.join(" + ")} )`, {
    x: rightBox.x + 28, y: formY + 47, class: "svg-mono", fill: COL.ink, "font-size": "12px",
  });
  addText(`Sum over all 8 nodes:  Σ w(vᵢ) = ${det.spread.toFixed(3)}  (${det.numComponents} component${det.numComponents === 1 ? "" : "s"})`, {
    x: rightBox.x + 28, y: formY + 67, class: "svg-tiny",
  });
}

// ---------------------------------------------------------------------------
// PILL 3 — Diversity Curve (Live Coarsening/Upsampling + R=3 Curves + Table 1)
// ---------------------------------------------------------------------------

function renderDiversityCurveScene() {
  const { pair, dcA1, dcA2, dcB, metrics } = state.triple;
  const famA = FAMILY_META[pair.a];
  const famB = FAMILY_META[pair.b];
  const curI = state.cardinality;

  // Left Column: 3 stacked live-morphing graph snapshots at cardinality i
  const stack = [
    { key: "A1", dc: dcA1, label: `A₁ · ${famA.short}`, origN: dcA1.originalN, color: COL.famA,  y: 8 },
    { key: "A2", dc: dcA2, label: `A₂ · ${famA.short}`, origN: dcA2.originalN, color: COL.famA2, y: 162 },
    { key: "B",  dc: dcB,  label: `B · ${famB.short}`,  origN: dcB.originalN,  color: COL.famB,  y: 316 },
  ];

  for (const item of stack) {
    const box = { x: 16, y: item.y, w: 428, h: 144 };
    const snap = item.dc.snapshots[curI];
    const val = item.dc.meanCurve[curI];
    const isInterp = curI < item.dc.minReached;
    const isHov = state.hoverGraphKey === item.key;

    const gCard = el("g", { style: "cursor:pointer" });
    el("rect", {
      x: box.x, y: box.y, width: box.w, height: box.h, rx: 4,
      class: "panel",
      stroke: isHov ? item.color : COL.border,
      "stroke-width": isHov ? 1.4 : 1,
    }, gCard);

    let modeText, modeCol;
    if (isInterp) {
      modeText = `Interpolated (${item.dc.minReached} comp → ${curI})`;
      modeCol = COL.amber;
    } else if (curI < item.origN) {
      modeText = `Coarsened ${item.origN} → ${curI}`;
      modeCol = COL.amber;
    } else if (curI > item.origN) {
      modeText = `Upsampled ${item.origN} → ${curI}`;
      modeCol = COL.indigo;
    } else {
      modeText = `Original n = ${item.origN}`;
      modeCol = COL.muted;
    }

    el("rect", { x: box.x + 14, y: box.y + 19, width: 8, height: 8, rx: 1.5, fill: item.color }, gCard);
    addText(item.label, { x: box.x + 28, y: box.y + 27, class: "svg-label" }, gCard);
    addText(modeText, { x: box.x + 14, y: box.y + 51, class: "svg-tiny", fill: modeCol }, gCard);

    addText("DivCurve(i)", { x: box.x + 14, y: box.y + 92, class: "svg-tiny" }, gCard);
    addText(val.toFixed(2), {
      x: box.x + 14, y: box.y + 118,
      class: "svg-mono", fill: item.color, "font-size": "22px", "font-weight": "600",
    }, gCard);

    drawGraphInBox(snap, { x: box.x + 186, y: box.y + 8, w: 230, h: 128 }, {
      nodeColor: item.color,
      edgeColor: item.color,
      edgeOpacity: snap.edges.length > 80 ? 0.16 : 0.30,
      nodeRadius: snap.n > 20 ? 3.8 : 4.7,
      pad: 16,
      showMass: true,
    });

    gCard.addEventListener("mouseenter", () => {
      state.hoverGraphKey = item.key;
      renderStage();
    });
    gCard.addEventListener("mouseleave", () => {
      state.hoverGraphKey = null;
      renderStage();
    });
  }

  // Right Top: Interactive Diversity Curves Plot (i = 1..29)
  const plotCard = { x: 462, y: 8, w: 722, h: 320 };
  el("rect", { x: plotCard.x, y: plotCard.y, width: plotCard.w, height: plotCard.h, rx: 4, class: "panel" });
  addText("Diversity Curves  DivCurve(G)ᵢ  (mean over R = 3 random sequences · drag chart to scrub)", {
    x: plotCard.x + 16, y: plotCard.y + 24, class: "svg-label",
  });

  const p = { x0: plotCard.x + 54, x1: plotCard.x + plotCard.w - 30, y0: plotCard.y + 54, y1: plotCard.y + plotCard.h - 38 };
  const allVals = [...dcA1.meanCurve.slice(1), ...dcA2.meanCurve.slice(1), ...dcB.meanCurve.slice(1)];
  const yMax = Math.max(10, Math.ceil(Math.max(...allVals) * 1.14));
  const xOfI = i => p.x0 + ((i - 1) / (MAX_CARDINALITY - 1)) * (p.x1 - p.x0);
  const yOfV = v => p.y1 - (v / yMax) * (p.y1 - p.y0);

  const yStep = yMax <= 12 ? 2 : (yMax <= 20 ? 4 : 5);
  for (let v = 0; v <= yMax; v += yStep) {
    const y = yOfV(v);
    el("line", { x1: p.x0, x2: p.x1, y1: y, y2: y, class: v === 0 ? "axis-line" : "grid-line" });
    addText(String(v), { x: p.x0 - 10, y: y + 4, "text-anchor": "end", class: "svg-tiny" });
  }

  for (const refN of [10, 26]) {
    const rx = xOfI(refN);
    el("line", {
      x1: rx, x2: rx, y1: p.y0, y2: p.y1,
      stroke: "#2d3038", "stroke-width": 1, "stroke-dasharray": "2 4",
    });
    addText(`orig n=${refN}`, { x: rx, y: p.y0 - 8, "text-anchor": "middle", class: "svg-tiny", fill: "#6f7480" });
  }

  for (const i of [1, 5, 10, 15, 20, 25, 29]) {
    const x = xOfI(i);
    el("line", { x1: x, x2: x, y1: p.y1, y2: p.y1 + 5, class: "axis-line" });
    addText(String(i), { x, y: p.y1 + 19, "text-anchor": "middle", class: "svg-tiny" });
  }
  addText("Matched cardinality i (nodes)", {
    x: (p.x0 + p.x1) / 2, y: plotCard.y + plotCard.h - 7, "text-anchor": "middle", class: "svg-tiny",
  });

  const curves = [
    { key: "B",  dc: dcB,  color: COL.famB,  dash: null,  label: `B (${famB.short})` },
    { key: "A2", dc: dcA2, color: COL.famA2, dash: "6 4", label: `A₂ (${famA.short}, 26)` },
    { key: "A1", dc: dcA1, color: COL.famA,  dash: null,  label: `A₁ (${famA.short}, 10)` },
  ];

  for (const c of curves) {
    const dim = state.hoverGraphKey !== null && state.hoverGraphKey !== c.key;
    for (const rep of c.dc.repeatCurves) {
      const dPath = Array.from({ length: MAX_CARDINALITY }, (_, idx) => {
        const i = idx + 1;
        return `${idx === 0 ? "M" : "L"}${xOfI(i).toFixed(1)},${yOfV(rep[i]).toFixed(1)}`;
      }).join(" ");
      el("path", {
        d: dPath, fill: "none", stroke: c.color,
        "stroke-width": 1, opacity: dim ? 0.05 : 0.16,
      });
    }
  }

  for (const c of curves) {
    const isH = state.hoverGraphKey === c.key;
    const dim = state.hoverGraphKey !== null && !isH;
    const dPath = Array.from({ length: MAX_CARDINALITY }, (_, idx) => {
      const i = idx + 1;
      return `${idx === 0 ? "M" : "L"}${xOfI(i).toFixed(1)},${yOfV(c.dc.meanCurve[i]).toFixed(1)}`;
    }).join(" ");
    el("path", {
      d: dPath,
      fill: "none",
      stroke: c.color,
      "stroke-width": isH ? 3.2 : 2.3,
      "stroke-dasharray": c.dash || undefined,
      opacity: dim ? 0.25 : 0.96,
    });
  }

  const px = xOfI(curI);
  el("line", { x1: px, x2: px, y1: p.y0, y2: p.y1, stroke: COL.ink, "stroke-width": 1.2, opacity: 0.48 });
  el("rect", { x: px - 22, y: p.y0 - 1, width: 44, height: 18, rx: 3, fill: COL.ink });
  addText(`i = ${curI}`, {
    x: px, y: p.y0 + 11.5, "text-anchor": "middle",
    fill: COL.bg, "font-family": "var(--mono)", "font-size": "10.5px", "font-weight": "700",
  });

  for (const c of curves) {
    const vy = yOfV(c.dc.meanCurve[curI]);
    el("circle", { cx: px, cy: vy, r: 4.8, fill: c.color, stroke: COL.bg, "stroke-width": 1.6 });
  }

  const scrubRect = el("rect", {
    x: p.x0 - 8, y: p.y0, width: p.x1 - p.x0 + 16, height: p.y1 - p.y0,
    fill: "transparent", class: "scrub-zone",
  });
  const scrubFromEvent = ev => {
    const rect = svg.getBoundingClientRect();
    const sx = ((ev.clientX - rect.left) / rect.width) * 1200;
    const raw = 1 + ((sx - p.x0) / (p.x1 - p.x0)) * (MAX_CARDINALITY - 1);
    const nextI = Math.max(1, Math.min(MAX_CARDINALITY, Math.round(raw)));
    if (nextI !== state.cardinality) {
      state.cardinality = nextI;
      renderStage();
      updateSliderDisplay();
    }
  };
  scrubRect.addEventListener("pointerdown", ev => {
    stopPlayback();
    state.draggingScrub = true;
    scrubRect.setPointerCapture(ev.pointerId);
    scrubFromEvent(ev);
    renderControls();
  });
  scrubRect.addEventListener("pointermove", ev => {
    if (state.draggingScrub) scrubFromEvent(ev);
  });
  scrubRect.addEventListener("pointerup", () => {
    state.draggingScrub = false;
  });

  // Right Bottom-Left: L2 Curve Distance Flip
  const bLeft = { x: 462, y: 342, w: 344, h: 118 };
  el("rect", { x: bLeft.x, y: bLeft.y, width: bLeft.w, height: bLeft.h, rx: 4, class: "panel" });
  addText("Diversity Curve L² Distance", { x: bLeft.x + 14, y: bLeft.y + 22, class: "svg-label" });
  el("rect", {
    x: bLeft.x + bLeft.w - 94, y: bLeft.y + 9, width: 80, height: 20, rx: 3,
    fill: "rgba(110, 168, 161, 0.12)", stroke: "rgba(110, 168, 161, 0.5)",
  });
  addText("✓ FIXED", {
    x: bLeft.x + bLeft.w - 54, y: bLeft.y + 23, "text-anchor": "middle",
    fill: COL.famA2, "font-family": "var(--mono)", "font-size": "10.5px", "font-weight": "600",
  });

  const maxCD = Math.max(metrics.curveSame, metrics.curveDiff, 1);
  const cbw = bLeft.w - 92;
  const cdRows = [
    { lbl: "d(A₁, A₂) same family", val: metrics.curveSame, col: COL.famA, y: bLeft.y + 52 },
    { lbl: "d(A₁, B)  diff family", val: metrics.curveDiff, col: COL.famB, y: bLeft.y + 88 },
  ];
  for (const r of cdRows) {
    addText(r.lbl, { x: bLeft.x + 14, y: r.y, class: "svg-tiny", fill: COL.inkSoft });
    el("rect", { x: bLeft.x + 14, y: r.y + 6, width: cbw, height: 8, rx: 2, fill: COL.chip });
    el("rect", {
      x: bLeft.x + 14, y: r.y + 6,
      width: Math.max(6, (r.val / maxCD) * cbw), height: 8, rx: 2, fill: r.col,
    });
    addText(r.val.toFixed(2), {
      x: bLeft.x + bLeft.w - 14, y: r.y + 14, "text-anchor": "end",
      class: "svg-mono", fill: r.col, "font-size": "12.5px", "font-weight": "600",
    });
  }

  // Right Bottom-Right: Verified Table 1 Benchmark Mini-Bars
  const bRight = { x: 822, y: 342, w: 362, h: 118 };
  el("rect", { x: bRight.x, y: bRight.y, width: bRight.w, height: bRight.h, rx: 4, class: "panel" });
  addText("Verified Table 1 · Silhouette (240 graphs)", { x: bRight.x + 14, y: bRight.y + 22, class: "svg-label" });

  const mini = [
    { name: "Diversity Curves", val: 0.423, col: COL.famA },
    { name: "Shortest-Path Kernel", val: 0.284, col: COL.indigo },
    { name: "FEATHER", val: 0.108, col: "#6c717d" },
    { name: "Spread Func (no coarse)", val: 0.033, col: COL.famB },
  ];
  const mbX = bRight.x + 162;
  const mbW = 136;
  mini.forEach((m, idx) => {
    const ry = bRight.y + 42 + idx * 18;
    addText(m.name, {
      x: bRight.x + 14, y: ry + 4, class: "svg-tiny",
      fill: idx === 0 ? COL.ink : COL.muted,
    });
    el("rect", { x: mbX, y: ry - 4, width: mbW, height: 7, rx: 2, fill: COL.chip });
    el("rect", {
      x: mbX, y: ry - 4, width: Math.max(4, (m.val / 0.45) * mbW), height: 7, rx: 2,
      fill: m.col, opacity: idx === 0 ? 1 : 0.8,
    });
    addText(m.val.toFixed(3), {
      x: bRight.x + bRight.w - 14, y: ry + 4, "text-anchor": "end",
      class: "svg-mono", fill: m.col, "font-size": "11.5px", "font-weight": "600",
    });
  });
}

// ---------------------------------------------------------------------------
// PILL 4 — Expressivity (Theorem 3 House vs K_{2,3} & Proposition 3 1-WL Pair)
// ---------------------------------------------------------------------------

function renderExpressivityScene() {
  const ex = state.examples[state.expMode];
  const sides = [
    {
      side: "left",
      name: ex.leftName,
      deck: ex.left,
      selectedIdx: state.leftEdgeIdx % ex.left.items.length,
      color: COL.famA,
      x: 16,
    },
    {
      side: "right",
      name: ex.rightName,
      deck: ex.right,
      selectedIdx: state.rightEdgeIdx % ex.right.items.length,
      color: COL.famB,
      x: 612,
    },
  ];

  for (const s of sides) {
    const box = { x: s.x, y: 8, w: 572, h: 312 };
    const activeItem = s.deck.items[s.selectedIdx];
    const origG = s.deck.original;

    el("rect", { x: box.x, y: box.y, width: box.w, height: box.h, rx: 4, class: "panel" });
    addText(s.name, { x: box.x + 16, y: box.y + 26, class: "svg-label", fill: s.color });
    addText(`Original n=${origG.n}:  Div = ${s.deck.originalSpread.toFixed(3)}`, {
      x: box.x + box.w - 16, y: box.y + 26, "text-anchor": "end", class: "svg-sub",
    });

    const origArea = { x: box.x + 14, y: box.y + 42, w: 236, h: 204 };
    const coords = origG.nodes.map(nd => mapPt(nd, origArea, 26));

    origG.edges.forEach(([u, v], eIdx) => {
      const [x1, y1] = coords[u];
      const [x2, y2] = coords[v];
      const isActive = eIdx === s.selectedIdx;
      el("line", {
        x1, y1, x2, y2,
        stroke: isActive ? COL.amber : s.color,
        "stroke-width": isActive ? 3.8 : 1.9,
        "stroke-opacity": isActive ? 1 : 0.42,
        "stroke-dasharray": isActive ? "6 3" : undefined,
        class: "g-edge",
      });
      const hit = el("line", { x1, y1, x2, y2, class: "g-edge-hit" });
      hit.addEventListener("mouseenter", () => {
        if (s.side === "left" && state.leftEdgeIdx !== eIdx) {
          state.leftEdgeIdx = eIdx;
          renderStage();
        } else if (s.side === "right" && state.rightEdgeIdx !== eIdx) {
          state.rightEdgeIdx = eIdx;
          renderStage();
        }
      });
      hit.addEventListener("pointerdown", ev => {
        ev.preventDefault();
        stopPlayback();
        if (s.side === "left") state.leftEdgeIdx = eIdx;
        else state.rightEdgeIdx = eIdx;
        render();
      });
    });

    for (let i = 0; i < origG.n; i++) {
      const [cx, cy] = coords[i];
      const onEdge = activeItem.edge[0] === i || activeItem.edge[1] === i;
      el("circle", {
        cx, cy, r: onEdge ? 11.5 : 9.5,
        fill: COL.surface,
        stroke: onEdge ? COL.amber : s.color,
        "stroke-width": onEdge ? 2.4 : 1.9,
      });
      addText(String(i + 1), {
        x: cx, y: cy + 3.8, "text-anchor": "middle",
        fill: onEdge ? COL.amber : s.color,
        "font-family": "var(--mono)", "font-size": "10.5px", "font-weight": "600",
      });
    }

    const arrowX = box.x + 256;
    const arrowY = box.y + 142;
    el("path", {
      d: `M${arrowX},${arrowY} L${arrowX + 38},${arrowY} M${arrowX + 31},${arrowY - 6} L${arrowX + 38},${arrowY} L${arrowX + 31},${arrowY + 6}`,
      fill: "none", stroke: COL.amber, "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round",
    });
    addText(`G / e`, { x: arrowX + 19, y: arrowY - 11, "text-anchor": "middle", class: "svg-tiny", fill: COL.amber });
    addText(`(${activeItem.edge[0] + 1},${activeItem.edge[1] + 1})`, {
      x: arrowX + 19, y: arrowY + 18, "text-anchor": "middle", class: "svg-tiny",
    });

    const conBox = { x: box.x + 306, y: box.y + 42, w: 250, h: 204 };
    el("rect", {
      x: conBox.x, y: conBox.y, width: conBox.w, height: conBox.h, rx: 4,
      fill: COL.surfaceAlt, stroke: COL.border,
    });
    addText(`Contracted (n = ${activeItem.contracted.n})`, {
      x: conBox.x + 12, y: conBox.y + 20, class: "svg-tiny", fill: COL.inkSoft,
    });
    addText(`Div = ${activeItem.spread.toFixed(3)}`, {
      x: conBox.x + conBox.w - 12, y: conBox.y + 20, "text-anchor": "end",
      class: "svg-mono", fill: COL.amber, "font-size": "12px", "font-weight": "600",
    });

    drawGraphInBox(activeItem.contracted, { x: conBox.x + 14, y: conBox.y + 26, w: conBox.w - 28, h: 152 }, {
      nodeColor: s.color,
      edgeColor: s.color,
      edgeOpacity: 0.55,
      nodeRadius: 7.0,
      pad: 22,
      showMass: true,
    });

    addText(activeItem.shape, {
      x: conBox.x + conBox.w / 2, y: conBox.y + conBox.h - 10, "text-anchor": "middle",
      class: "svg-tiny", fill: COL.muted,
    });

    const chips = s.deck.items;
    const chipGap = 6;
    const totalW = box.w - 32;
    const chipW = (totalW - chipGap * (chips.length - 1)) / chips.length;
    chips.forEach((it, idx) => {
      const cx = box.x + 16 + idx * (chipW + chipGap);
      const cy = box.y + 258;
      const isAct = idx === s.selectedIdx;
      const cg = el("g", { class: "deck-chip" });
      el("rect", {
        x: cx, y: cy, width: chipW, height: 42, rx: 3,
        fill: isAct ? "rgba(201, 166, 107, 0.14)" : COL.surfaceAlt,
        stroke: isAct ? COL.amber : COL.border,
        "stroke-width": isAct ? 1.4 : 1,
      }, cg);
      addText(`(${it.edge[0] + 1},${it.edge[1] + 1})`, {
        x: cx + chipW / 2, y: cy + 16, "text-anchor": "middle",
        class: "svg-tiny", fill: isAct ? COL.amber : COL.muted,
      }, cg);
      addText(it.spread.toFixed(3), {
        x: cx + chipW / 2, y: cy + 33, "text-anchor": "middle",
        class: "svg-mono", fill: isAct ? COL.ink : s.color, "font-size": "11.5px", "font-weight": "600",
      }, cg);

      cg.addEventListener("mouseenter", () => {
        if (s.side === "left" && state.leftEdgeIdx !== idx) {
          state.leftEdgeIdx = idx;
          renderStage();
        } else if (s.side === "right" && state.rightEdgeIdx !== idx) {
          state.rightEdgeIdx = idx;
          renderStage();
        }
      });
      cg.addEventListener("pointerdown", ev => {
        ev.preventDefault();
        stopPlayback();
        if (s.side === "left") state.leftEdgeIdx = idx;
        else state.rightEdgeIdx = idx;
        render();
      });
    });
  }

  // Bottom Strip: Full 1-Edge Contraction Deck Distribution & Separation Proof
  const strip = { x: 16, y: 334, w: 1168, h: 126 };
  el("rect", { x: strip.x, y: strip.y, width: strip.w, height: strip.h, rx: 4, class: "panel" });
  addText(ex.title, { x: strip.x + 18, y: strip.y + 24, class: "svg-label" });

  const gap = Math.abs(ex.right.meanSpread - ex.left.meanSpread);
  el("rect", {
    x: strip.x + strip.w - 196, y: strip.y + 10, width: 180, height: 22, rx: 3,
    fill: "rgba(141, 153, 190, 0.12)", stroke: "rgba(141, 153, 190, 0.5)",
  });
  addText(`✓ SEPARATED  Δ = ${gap.toFixed(3)}`, {
    x: strip.x + strip.w - 106, y: strip.y + 25, "text-anchor": "middle",
    fill: COL.indigo, "font-family": "var(--mono)", "font-size": "10.5px", "font-weight": "600",
  });

  const allSp = [...ex.left.items.map(i => i.spread), ...ex.right.items.map(i => i.spread)];
  const lo = Math.min(...allSp) - 0.03;
  const hi = Math.max(...allSp) + 0.03;
  const ax0 = strip.x + 150;
  const ax1 = strip.x + strip.w - 160;
  const xOfSp = v => ax0 + ((v - lo) / Math.max(hi - lo, 1e-6)) * (ax1 - ax0);

  const yTop = strip.y + 52;
  const yBot = strip.y + 82;
  el("line", { x1: ax0, x2: ax1, y1: yTop, y2: yTop, class: "axis-line" });
  el("line", { x1: ax0, x2: ax1, y1: yBot, y2: yBot, class: "axis-line" });

  addText(ex.leftShort || ex.leftName, { x: strip.x + 18, y: yTop + 4, class: "svg-tiny", fill: COL.famA });
  addText(ex.rightShort || ex.rightName, { x: strip.x + 18, y: yBot + 4, class: "svg-tiny", fill: COL.famB });

  addText(`mean = ${ex.left.meanSpread.toFixed(3)}`, {
    x: strip.x + strip.w - 18, y: yTop + 4, "text-anchor": "end",
    class: "svg-mono", fill: COL.famA, "font-size": "12.5px", "font-weight": "600",
  });
  addText(`mean = ${ex.right.meanSpread.toFixed(3)}`, {
    x: strip.x + strip.w - 18, y: yBot + 4, "text-anchor": "end",
    class: "svg-mono", fill: COL.famB, "font-size": "12.5px", "font-weight": "600",
  });

  const plotDots = (items, yBase, color, activeIdx) => {
    const bucket = new Map();
    items.forEach((it, idx) => {
      const key = it.spread.toFixed(4);
      const count = bucket.get(key) || 0;
      bucket.set(key, count + 1);
      const cx = xOfSp(it.spread);
      const cy = yBase + (count === 0 ? 0 : (count % 2 === 1 ? -1 : 1) * Math.ceil(count / 2) * 5.2);
      const isAct = idx === activeIdx;
      el("circle", {
        cx, cy, r: isAct ? 6.0 : 4.0,
        fill: isAct ? COL.amber : color,
        stroke: COL.bg, "stroke-width": 1.4,
      });
    });
  };
  plotDots(ex.left.items, yTop, COL.famA, state.leftEdgeIdx % ex.left.items.length);
  plotDots(ex.right.items, yBot, COL.famB, state.rightEdgeIdx % ex.right.items.length);

  for (const [mVal, yRow, col] of [
    [ex.left.meanSpread, yTop, COL.famA],
    [ex.right.meanSpread, yBot, COL.famB],
  ]) {
    const mx = xOfSp(mVal);
    el("line", { x1: mx, x2: mx, y1: yRow - 12, y2: yRow + 12, stroke: col, "stroke-width": 2.2 });
  }

  addText(ex.note, { x: strip.x + 18, y: strip.y + strip.h - 14, class: "svg-note" });
}

// ---------------------------------------------------------------------------
// Bottom Contextual Controls Bar
// ---------------------------------------------------------------------------

function makeFamilyPairControl() {
  const wrap = document.createElement("span");
  wrap.className = "ctrl-group";
  const lbl = document.createElement("span");
  lbl.className = "ctrl-label";
  lbl.textContent = "Families:";
  wrap.appendChild(lbl);

  const seg = document.createElement("span");
  seg.className = "seg";
  seg.setAttribute("role", "group");
  seg.setAttribute("aria-label", "Graph family pair");
  for (const p of FAMILY_PAIRS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = p.label;
    btn.setAttribute("aria-pressed", String(state.pairId === p.id));
    btn.addEventListener("click", () => {
      state.pairId = p.id;
      state.triple = sampleComparisonTriple(state.pairId, state.tripleSeed);
      render();
    });
    seg.appendChild(btn);
  }
  wrap.appendChild(seg);

  const resample = document.createElement("button");
  resample.type = "button";
  resample.className = "linkbtn";
  resample.textContent = "Resample";
  resample.addEventListener("click", () => {
    state.tripleSeed += 1;
    state.triple = sampleComparisonTriple(state.pairId, state.tripleSeed);
    render();
  });
  wrap.appendChild(resample);
  return wrap;
}

function updateSliderDisplay() {
  const slider = document.getElementById("card-slider");
  const valEl = document.getElementById("card-val");
  if (slider) slider.value = String(state.cardinality);
  if (valEl) valEl.textContent = `i = ${state.cardinality}`;
}

function renderControls() {
  controlsBar.innerHTML = "";

  if (state.step === 0) {
    const startBtn = document.createElement("button");
    startBtn.type = "button";
    startBtn.className = "btn-primary";
    startBtn.textContent = "Start interactive walkthrough →";
    startBtn.addEventListener("click", () => goToStep(1));
    controlsBar.appendChild(startBtn);

    const meters = document.createElement("span");
    meters.className = "meters";
    meters.innerHTML =
      `<span class="meter"><span class="k">Table 1 Silhouette</span><span class="v hl-a">0.423</span></span>` +
      `<span class="meter"><span class="k">Best Baseline</span><span class="v">0.284</span></span>` +
      `<span class="meter"><span class="k">Regenerated Seeds</span><span class="v">10/10</span></span>`;
    controlsBar.appendChild(meters);

    const fine = document.createElement("span");
    fine.className = "fine";
    fine.textContent = "Press 0–5 or ← → to navigate sections";
    controlsBar.appendChild(fine);
    return;
  }

  if (state.step === 1) {
    controlsBar.appendChild(makeFamilyPairControl());
    const { metrics } = state.triple;
    const meters = document.createElement("span");
    meters.className = "meters";
    meters.innerHTML =
      `<span class="meter"><span class="k hl-a">d(A₁, A₂)</span><span class="v">${metrics.sfSame.toFixed(1)}</span></span>` +
      `<span class="meter"><span class="k hl-b">d(A₁, B)</span><span class="v">${metrics.sfDiff.toFixed(1)}</span></span>`;
    controlsBar.appendChild(meters);

    const fine = document.createElement("span");
    fine.className = "fine";
    fine.textContent = "Hover any graph to trace its curve · press 0–5 or ← →";
    controlsBar.appendChild(fine);
    return;
  }

  if (state.step === 2) {
    const presets = [
      { id: "clusters", label: "Two Clusters" },
      { id: "clique", label: "Dense Clique" },
      { id: "path", label: "Path" },
      { id: "star", label: "Star" },
      { id: "isolated", label: "Isolated" },
    ];
    const grp = document.createElement("span");
    grp.className = "ctrl-group";
    const lbl = document.createElement("span");
    lbl.className = "ctrl-label";
    lbl.textContent = "Preset:";
    grp.appendChild(lbl);

    const seg = document.createElement("span");
    seg.className = "seg";
    for (const pr of presets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = pr.label;
      btn.setAttribute("aria-pressed", String(state.presetName === pr.id));
      btn.addEventListener("click", () => {
        state.presetName = pr.id;
        state.editGraph = buildSpreadPreset(pr.id);
        state.selectedNode = null;
        state.hoverNode = null;
        render();
      });
      seg.appendChild(btn);
    }
    grp.appendChild(seg);

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "linkbtn";
    resetBtn.textContent = "Reset";
    resetBtn.addEventListener("click", () => {
      state.editGraph = buildSpreadPreset(state.presetName);
      state.selectedNode = null;
      render();
    });
    grp.appendChild(resetBtn);
    controlsBar.appendChild(grp);

    const det = spreadDetails(state.editGraph, 1.0);
    const meters = document.createElement("span");
    meters.className = "meters";
    meters.innerHTML =
      `<span class="meter"><span class="k hl-amber">Spread</span><span class="v">${det.spread.toFixed(2)}</span></span>` +
      `<span class="meter"><span class="k">Edges</span><span class="v">${state.editGraph.edges.length}</span></span>` +
      `<span class="meter"><span class="k">Components</span><span class="v">${det.numComponents}</span></span>`;
    controlsBar.appendChild(meters);
    return;
  }

  if (state.step === 3) {
    // Play / Pause + Cardinality slider
    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = `btn-primary${state.playing ? " playing" : ""}`;
    playBtn.textContent = state.playing ? "❚❚ Pause" : "▶ Play";
    playBtn.addEventListener("click", () => {
      if (state.playing) {
        stopPlayback();
        renderControls();
      } else {
        state.playing = true;
        if (state.cardinality >= MAX_CARDINALITY) state.cardinality = 1;
        state.playTimer = setInterval(() => {
          state.cardinality += 1;
          if (state.cardinality > MAX_CARDINALITY) state.cardinality = 1;
          renderStage();
          updateSliderDisplay();
        }, 280);
        renderControls();
      }
    });
    controlsBar.appendChild(playBtn);

    const sw = document.createElement("span");
    sw.className = "slider-wrap";
    const slider = document.createElement("input");
    slider.id = "card-slider";
    slider.type = "range";
    slider.min = "1";
    slider.max = String(MAX_CARDINALITY);
    slider.value = String(state.cardinality);
    slider.setAttribute("aria-label", "Cardinality i");
    slider.addEventListener("input", () => {
      stopPlayback();
      state.cardinality = Number(slider.value);
      renderStage();
      updateSliderDisplay();
      const pb = controlsBar.querySelector(".btn-primary");
      if (pb) {
        pb.classList.remove("playing");
        pb.textContent = "▶ Play";
      }
    });
    const valSpan = document.createElement("span");
    valSpan.id = "card-val";
    valSpan.className = "slider-val";
    valSpan.textContent = `i = ${state.cardinality}`;
    sw.appendChild(slider);
    sw.appendChild(valSpan);
    controlsBar.appendChild(sw);

    controlsBar.appendChild(makeFamilyPairControl());

    const fine = document.createElement("span");
    fine.className = "fine";
    fine.textContent = "Verified Table 1: 0.423 ± 0.034 (10/10 regenerated seeds pass)";
    controlsBar.appendChild(fine);
    return;
  }

  if (state.step === 5) {
    const cats = [
      { id: "all", label: "All" },
      { id: "method", label: "Core Method" },
      { id: "baselines", label: "Baselines" },
      { id: "models", label: "Models & Data" },
      { id: "eval", label: "Evaluation & Theory" },
    ];
    const grp = document.createElement("span");
    grp.className = "ctrl-group";
    const lbl = document.createElement("span");
    lbl.className = "ctrl-label";
    lbl.textContent = "Category:";
    grp.appendChild(lbl);

    const seg = document.createElement("span");
    seg.className = "seg";
    for (const c of cats) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = c.label;
      btn.setAttribute("aria-pressed", String(state.glossaryCat === c.id));
      btn.addEventListener("click", () => {
        state.glossaryCat = c.id;
        renderGlossary();
        renderControls();
      });
      seg.appendChild(btn);
    }
    grp.appendChild(seg);
    controlsBar.appendChild(grp);

    const search = document.createElement("input");
    search.type = "search";
    search.className = "search-input";
    search.placeholder = "Filter terms…";
    search.value = state.glossaryQuery;
    search.setAttribute("aria-label", "Filter glossary terms");
    search.addEventListener("input", () => {
      state.glossaryQuery = search.value;
      renderGlossary();
    });
    controlsBar.appendChild(search);

    const total = GLOSSARY_GROUPS.reduce((acc, g) => acc + g.items.length, 0);
    const fine = document.createElement("span");
    fine.className = "fine";
    fine.textContent = `${total} terms from arXiv:2605.06466v2 · press 0–5 or ← →`;
    controlsBar.appendChild(fine);
    return;
  }

  // Step 4 — Expressivity
  const grp = document.createElement("span");
  grp.className = "ctrl-group";
  const lbl = document.createElement("span");
  lbl.className = "ctrl-label";
  lbl.textContent = "Counterexample:";
  grp.appendChild(lbl);

  const seg = document.createElement("span");
  seg.className = "seg";
  for (const [id, title] of [
    ["theorem3", "Theorem 3 · House vs K₂,₃"],
    ["prop3", "Proposition 3 · 1-WL Blind"],
  ]) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = title;
    btn.setAttribute("aria-pressed", String(state.expMode === id));
    btn.addEventListener("click", () => {
      stopPlayback();
      state.expMode = id;
      state.leftEdgeIdx = 0;
      state.rightEdgeIdx = id === "theorem3" ? 4 : 0;
      render();
    });
    seg.appendChild(btn);
  }
  grp.appendChild(seg);
  controlsBar.appendChild(grp);

  const cycleBtn = document.createElement("button");
  cycleBtn.type = "button";
  cycleBtn.className = `btn-primary${state.expPlaying ? " playing" : ""}`;
  cycleBtn.textContent = state.expPlaying ? "❚❚ Stop" : "▶ Cycle edges";
  cycleBtn.addEventListener("click", () => {
    if (state.expPlaying) {
      stopPlayback();
      renderControls();
    } else {
      state.expPlaying = true;
      state.expTimer = setInterval(() => {
        const ex = state.examples[state.expMode];
        state.leftEdgeIdx = (state.leftEdgeIdx + 1) % ex.left.items.length;
        state.rightEdgeIdx = (state.rightEdgeIdx + 1) % ex.right.items.length;
        renderStage();
      }, 950);
      renderControls();
    }
  });
  controlsBar.appendChild(cycleBtn);

  const ex = state.examples[state.expMode];
  const fine = document.createElement("span");
  fine.className = "fine";
  fine.textContent = `Original: ${ex.left.originalSpread.toFixed(3)} = ${ex.right.originalSpread.toFixed(3)}  →  1-edge mean: ${ex.left.meanSpread.toFixed(3)} vs ${ex.right.meanSpread.toFixed(3)}`;
  controlsBar.appendChild(fine);
}

// ---------------------------------------------------------------------------
// Main Render Loop & Navigation
// ---------------------------------------------------------------------------

function renderStage() {
  if (state.step === 0) {
    overviewStage.classList.remove("is-hidden");
    glossaryStage.classList.add("is-hidden");
    svg.classList.add("is-hidden");
    renderOverview();
    return;
  }
  if (state.step === 5) {
    overviewStage.classList.add("is-hidden");
    glossaryStage.classList.remove("is-hidden");
    svg.classList.add("is-hidden");
    renderGlossary();
    return;
  }
  overviewStage.classList.add("is-hidden");
  glossaryStage.classList.add("is-hidden");
  svg.classList.remove("is-hidden");
  svg.textContent = "";
  if (state.step === 1) renderSizeTrap();
  else if (state.step === 2) renderSpreadScene();
  else if (state.step === 3) renderDiversityCurveScene();
  else renderExpressivityScene();
}

function render() {
  tabButtons.forEach((b, idx) => b.setAttribute("aria-checked", String(idx === state.step)));
  updateStory();
  renderStage();
  renderControls();
}

function goToStep(nextStep) {
  const clamped = Math.max(0, Math.min(5, nextStep));
  if (clamped === state.step) return;
  stopPlayback();
  state.hoverGraphKey = null;
  state.hoverNode = null;
  state.selectedNode = null;
  state.step = clamped;
  render();
}

tabButtons.forEach(btn => {
  btn.addEventListener("click", () => goToStep(Number(btn.dataset.step)));
});

window.addEventListener("keydown", ev => {
  if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA")) return;
  if (ev.key >= "0" && ev.key <= "5") {
    goToStep(Number(ev.key));
  } else if (ev.key === "ArrowRight") {
    goToStep((state.step + 1) % 6);
  } else if (ev.key === "ArrowLeft") {
    goToStep((state.step + 5) % 6);
  }
});

// Initial render
render();
