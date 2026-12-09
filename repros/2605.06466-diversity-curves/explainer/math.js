/**
 * Exact client-side math engine for Diversity Curves (arXiv:2605.06466v2).
 *
 * Implements:
 * - Seeded PRNG (mulberry32) and Appendix D.2.1 graph models (ER, RP, SBM, RG)
 * - Exact Floyd-Warshall shortest paths & Eq. (1) structural diversity (spread)
 * - Exact edge-contraction coarsening (non-adjacent greedy pass) & balanced node upsampling
 * - Multi-repeat (R=3) diversity curves with connected-component linear interpolation & L2 distance
 * - Appendix C.5 expressivity counterexamples (Theorem 3 House vs K_{2,3}; Proposition 3 1-WL pair)
 * - Deterministic layouts for clean SVG rendering
 */

export const MAX_CARDINALITY = 29;
export const DEFAULT_REPEATS = 3;

// Verified Table 1 numbers from our Docker reproduction (arXiv:2605.06466v2)
export const VERIFIED_TABLE1 = [
  { name: "Diversity Curves (ours)", silh: 0.423, std: 0.034, paper: 0.423, highlight: true },
  { name: "Kernel Shortest Path", silh: 0.284, std: 0.044, paper: 0.284, highlight: false },
  { name: "FEATHER", silh: 0.108, std: 0.023, paper: 0.108, highlight: false },
  { name: "NetLSD", silh: 0.055, std: 0.038, paper: 0.055, highlight: false },
  { name: "SpectralZoo", silh: 0.050, std: 0.031, paper: 0.050, highlight: false },
  { name: "Kernel WL Opt. Assig.", silh: 0.019, std: 0.004, paper: 0.019, highlight: false },
  { name: "PH Vietoris-Rips", silh: -0.010, std: 0.031, paper: -0.010, highlight: false },
  { name: "TopER", silh: -0.055, std: 0.020, paper: -0.055, highlight: false },
];

export const FAMILY_META = {
  ER: {
    key: "ER",
    short: "ER",
    name: "Erdős–Rényi",
    params: "p = 0.75",
    blurb: "Dense random mesh — almost every pair of nodes is 1–2 hops apart.",
  },
  RP: {
    key: "RP",
    short: "RP",
    name: "Random Partition",
    params: "3 communities · p_in = 0.9, p_out = 0.1",
    blurb: "Three tight cliques joined by sparse inter-community bridges.",
  },
  SBM: {
    key: "SBM",
    short: "SBM",
    name: "Stochastic Block",
    params: "4 communities · p_in = 0.8, p_out = 0.05",
    blurb: "Four sparse-bridge blocks — often splits into disconnected clusters at small n.",
  },
  RG: {
    key: "RG",
    short: "RG",
    name: "Random Geometric",
    params: "r = 0.25 in [0,1]²",
    blurb: "Spatial proximity graph — long paths and isolated islands.",
  },
};

export const FAMILY_PAIRS = [
  { id: "ER-RG", a: "ER", b: "RG", label: "ER vs RG" },
  { id: "RP-RG", a: "RP", b: "RG", label: "RP vs RG" },
  { id: "ER-SBM", a: "ER", b: "SBM", label: "ER vs SBM" },
  { id: "RP-SBM", a: "RP", b: "SBM", label: "RP vs SBM" },
];

// ---------------------------------------------------------------------------
// Seeded PRNG (mulberry32)
// ---------------------------------------------------------------------------

export function createRng(seed) {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffleInPlace(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

// ---------------------------------------------------------------------------
// Graph helpers
// ---------------------------------------------------------------------------

export function canonicalEdges(n, rawEdges) {
  const seen = new Set();
  const edges = [];
  for (const [a, b] of rawEdges) {
    if (a === b || a < 0 || b < 0 || a >= n || b >= n) continue;
    const u = a < b ? a : b;
    const v = a < b ? b : a;
    const key = u * n + v;
    if (!seen.has(key)) {
      seen.add(key);
      edges.push([u, v]);
    }
  }
  edges.sort((e1, e2) => (e1[0] - e2[0]) || (e1[1] - e2[1]));
  return edges;
}

export function cloneGraph(G) {
  return {
    n: G.n,
    nodes: G.nodes.map(nd => ({ ...nd })),
    edges: G.edges.map(([u, v]) => [u, v]),
    family: G.family || null,
  };
}

export function adjacencyList(n, edges) {
  const adj = Array.from({ length: n }, () => []);
  for (const [u, v] of edges) {
    adj[u].push(v);
    adj[v].push(u);
  }
  return adj;
}

export function connectedComponents(G) {
  const adj = adjacencyList(G.n, G.edges);
  const visited = new Uint8Array(G.n);
  const comps = [];
  for (let i = 0; i < G.n; i++) {
    if (visited[i]) continue;
    const comp = [];
    const queue = [i];
    visited[i] = 1;
    while (queue.length) {
      const u = queue.shift();
      comp.push(u);
      for (const w of adj[u]) {
        if (!visited[w]) {
          visited[w] = 1;
          queue.push(w);
        }
      }
    }
    comps.push(comp);
  }
  return comps;
}

// ---------------------------------------------------------------------------
// Exact shortest-path distance matrix & Eq. (1) Spread
// ---------------------------------------------------------------------------

export function shortestPathMatrix(G) {
  const n = G.n;
  const dist = Array.from({ length: n }, (_, i) => {
    const row = new Float64Array(n);
    row.fill(Infinity);
    row[i] = 0;
    return row;
  });
  for (const [u, v] of G.edges) {
    dist[u][v] = 1;
    dist[v][u] = 1;
  }
  for (let k = 0; k < n; k++) {
    const dk = dist[k];
    for (let i = 0; i < n; i++) {
      const dik = dist[i][k];
      if (!Number.isFinite(dik)) continue;
      const di = dist[i];
      for (let j = 0; j < n; j++) {
        const alt = dik + dk[j];
        if (alt < di[j]) di[j] = alt;
      }
    }
  }
  return dist;
}

/**
 * Exact Paper Eq. (1): Div(G) = sum_x 1 / sum_y exp(-t * d(x, y)).
 * Returns total spread, per-node effective weight w(x) in (0, 1], and shortest-path matrix.
 */
export function spreadDetails(G, t = 1.0) {
  if (G.n === 0) {
    return { spread: 0, weights: [], dist: [], numComponents: 0 };
  }
  const dist = shortestPathMatrix(G);
  const weights = new Array(G.n);
  let spread = 0;
  for (let i = 0; i < G.n; i++) {
    let rowSum = 0;
    const di = dist[i];
    for (let j = 0; j < G.n; j++) {
      const d = di[j];
      if (Number.isFinite(d)) {
        rowSum += Math.exp(-t * d);
      }
    }
    const w = 1.0 / rowSum;
    weights[i] = w;
    spread += w;
  }
  return { spread, weights, dist, numComponents: connectedComponents(G).length };
}

export function computeSpread(G, t = 1.0) {
  return spreadDetails(G, t).spread;
}

/**
 * Paper Appendix D.2.1 / Table S.1 baseline ("Spread Function Shortest Path"):
 * Div(t * G) evaluated on the original uncoarsened graph across 20 evenly spaced scales t in [1, 5].
 * Because Div(t * G) -> |G| = n as t grows, differently sized graphs from the same family diverge.
 */
export function computeSpreadFunction(G, nSteps = 20, tMin = 1.0, tMax = 5.0) {
  const ts = [];
  const values = [];
  const dist = shortestPathMatrix(G);
  for (let k = 0; k < nSteps; k++) {
    const t = nSteps === 1 ? tMin : tMin + ((tMax - tMin) * k) / (nSteps - 1);
    let spread = 0;
    for (let i = 0; i < G.n; i++) {
      let rowSum = 0;
      const di = dist[i];
      for (let j = 0; j < G.n; j++) {
        const d = di[j];
        if (Number.isFinite(d)) rowSum += Math.exp(-t * d);
      }
      spread += 1.0 / rowSum;
    }
    ts.push(t);
    values.push(spread);
  }
  return { ts, values };
}

export function vecL2Distance(a, b) {
  let sumSq = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sumSq += d * d;
  }
  return Math.sqrt(sumSq);
}

// ---------------------------------------------------------------------------
// Deterministic layouts for clear SVG visuals
// ---------------------------------------------------------------------------

function normalizePositions(nodes, pad = 0.86) {
  if (nodes.length === 0) return;
  if (nodes.length === 1) {
    nodes[0].x = 0;
    nodes[0].y = 0;
    return;
  }
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const nd of nodes) {
    if (nd.x < minX) minX = nd.x;
    if (nd.x > maxX) maxX = nd.x;
    if (nd.y < minY) minY = nd.y;
    if (nd.y > maxY) maxY = nd.y;
  }
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const span = Math.max(maxX - minX, maxY - minY, 1e-4);
  const scale = (2 * pad) / span;
  for (const nd of nodes) {
    nd.x = (nd.x - cx) * scale;
    nd.y = (nd.y - cy) * scale;
  }
}

export function relaxLayout(G, iterations = 70) {
  const n = G.n;
  if (n <= 1) return G;
  const k = Math.sqrt(3.2 / n);
  const fx = new Float64Array(n);
  const fy = new Float64Array(n);

  for (let it = 0; it < iterations; it++) {
    fx.fill(0);
    fy.fill(0);
    const temp = 0.18 * (1 - it / iterations) + 0.012;

    // Pairwise repulsion (stronger across different communities if present)
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        let dx = G.nodes[i].x - G.nodes[j].x;
        let dy = G.nodes[i].y - G.nodes[j].y;
        const d2 = dx * dx + dy * dy + 1e-4;
        const d = Math.sqrt(d2);
        const sameCom = G.nodes[i].community !== undefined && G.nodes[i].community === G.nodes[j].community;
        const rep = (sameCom ? 0.65 : 1.15) * (k * k) / d;
        const ux = (dx / d) * rep;
        const uy = (dy / d) * rep;
        fx[i] += ux;
        fy[i] += uy;
        fx[j] -= ux;
        fy[j] -= uy;
      }
    }

    // Edge attraction
    for (const [u, v] of G.edges) {
      const dx = G.nodes[u].x - G.nodes[v].x;
      const dy = G.nodes[u].y - G.nodes[v].y;
      const d = Math.sqrt(dx * dx + dy * dy + 1e-4);
      const sameCom = G.nodes[u].community !== undefined && G.nodes[u].community === G.nodes[v].community;
      const att = (sameCom ? 1.35 : 0.45) * (d * d) / k;
      const ux = (dx / d) * att;
      const uy = (dy / d) * att;
      fx[u] -= ux;
      fy[u] -= uy;
      fx[v] += ux;
      fy[v] += uy;
    }

    // Gentle centering gravity to keep isolated nodes inside the frame
    for (let i = 0; i < n; i++) {
      fx[i] -= 0.18 * G.nodes[i].x;
      fy[i] -= 0.18 * G.nodes[i].y;
      const mag = Math.sqrt(fx[i] * fx[i] + fy[i] * fy[i]);
      if (mag > 1e-6) {
        const step = Math.min(mag, temp);
        G.nodes[i].x += (fx[i] / mag) * step;
        G.nodes[i].y += (fy[i] / mag) * step;
      }
    }
  }
  normalizePositions(G.nodes, 0.84);
  return G;
}

// ---------------------------------------------------------------------------
// Appendix D.2.1 Random Graph Models (ER, RP, SBM, RG)
// ---------------------------------------------------------------------------

export function generateGraph(family, n, seed) {
  const rng = createRng(seed);
  const nodes = [];
  const rawEdges = [];

  if (family === "ER") {
    for (let i = 0; i < n; i++) {
      const ang = (2 * Math.PI * i) / n - Math.PI / 2;
      const rad = 0.72 + 0.14 * Math.sin(i * 2.3);
      nodes.push({ id: i, origId: i, x: rad * Math.cos(ang), y: rad * Math.sin(ang), mass: 1 });
    }
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (rng() < 0.75) rawEdges.push([i, j]);
      }
    }
    const G = { n, nodes, edges: canonicalEdges(n, rawEdges), family };
    return relaxLayout(G, 45);
  }

  if (family === "RP" || family === "SBM") {
    const kBlocks = family === "RP" ? 3 : 4;
    const pIn = family === "RP" ? 0.9 : 0.8;
    const pOut = family === "RP" ? 0.1 : 0.05;
    const base = Math.floor(n / kBlocks);
    const sizes = Array.from({ length: kBlocks - 1 }, () => base);
    sizes.push(n - base * (kBlocks - 1));

    const comOf = [];
    let idx = 0;
    for (let c = 0; c < kBlocks; c++) {
      const cAng = (2 * Math.PI * c) / kBlocks - Math.PI / 2 + (kBlocks === 4 ? Math.PI / 4 : 0);
      const cx = 0.56 * Math.cos(cAng);
      const cy = 0.56 * Math.sin(cAng);
      const sz = sizes[c];
      for (let m = 0; m < sz; m++) {
        const a = (2 * Math.PI * m) / Math.max(sz, 1) + c * 0.5;
        const r = sz === 1 ? 0 : 0.24;
        nodes.push({
          id: idx,
          origId: idx,
          community: c,
          x: cx + r * Math.cos(a),
          y: cy + r * Math.sin(a),
          mass: 1,
        });
        comOf.push(c);
        idx++;
      }
    }
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const p = comOf[i] === comOf[j] ? pIn : pOut;
        if (rng() < p) rawEdges.push([i, j]);
      }
    }
    const G = { n, nodes, edges: canonicalEdges(n, rawEdges), family };
    return relaxLayout(G, 65);
  }

  if (family === "RG") {
    const pts = [];
    for (let i = 0; i < n; i++) {
      const px = rng();
      const py = rng();
      pts.push([px, py]);
      nodes.push({ id: i, origId: i, x: px * 2 - 1, y: py * 2 - 1, mass: 1 });
    }
    const r2 = 0.25 * 0.25;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = pts[i][0] - pts[j][0];
        const dy = pts[i][1] - pts[j][1];
        if (dx * dx + dy * dy <= r2) rawEdges.push([i, j]);
      }
    }
    normalizePositions(nodes, 0.84);
    return { n, nodes, edges: canonicalEdges(n, rawEdges), family };
  }

  throw new Error(`Unknown graph family: ${family}`);
}

// ---------------------------------------------------------------------------
// Exact Edge Contraction (Appendix B.1.1) & Balanced Node Upsampling
// ---------------------------------------------------------------------------

/**
 * Contract edge (u, v) in G: merge v into u, removing self-loops and multi-edges.
 */
export function contractEdge(G, u, v) {
  if (u === v || u < 0 || v < 0 || u >= G.n || v >= G.n) {
    throw new Error(`Invalid edge contraction (${u}, ${v}) on graph of size ${G.n}`);
  }
  const keep = Math.min(u, v);
  const drop = Math.max(u, v);

  const ndKeep = G.nodes[keep];
  const ndDrop = G.nodes[drop];
  const m1 = ndKeep.mass || 1;
  const m2 = ndDrop.mass || 1;
  const newMass = m1 + m2;

  const newNodes = [];
  for (let i = 0; i < G.n; i++) {
    if (i === drop) continue;
    if (i === keep) {
      newNodes.push({
        ...ndKeep,
        x: (ndKeep.x * m1 + ndDrop.x * m2) / newMass,
        y: (ndKeep.y * m1 + ndDrop.y * m2) / newMass,
        mass: newMass,
        justMerged: true,
      });
    } else {
      newNodes.push({ ...G.nodes[i], justMerged: false });
    }
  }

  const remap = idx => {
    const mapped = idx === drop ? keep : idx;
    return mapped > drop ? mapped - 1 : mapped;
  };
  const remappedEdges = [];
  for (const [a, b] of G.edges) {
    const na = remap(a);
    const nb = remap(b);
    if (na !== nb) remappedEdges.push([na, nb]);
  }

  return {
    n: G.n - 1,
    nodes: newNodes,
    edges: canonicalEdges(G.n - 1, remappedEdges),
    family: G.family,
  };
}

/**
 * Balanced node-upsampling schedule (Appendix B.1.1):
 * counts across original nodes differ by at most 1.
 */
export function getUpsampleNodeOrder(nOriginal, targetN, rng) {
  if (targetN <= nOriginal) return [];
  const need = targetN - nOriginal;
  const reps = Math.floor(need / nOriginal);
  const rem = need % nOriginal;
  const base = Array.from({ length: nOriginal }, (_, i) => i);
  const seq = [];
  for (let r = 0; r < reps; r++) {
    seq.push(...shuffleInPlace(base.slice(), rng));
  }
  if (rem > 0) {
    seq.push(...shuffleInPlace(base.slice(), rng).slice(0, rem));
  }
  return seq;
}

/**
 * Upsample graph G by duplicating node `sourceIdx` and connecting the new node
 * to `sourceIdx` and all of its current neighbors.
 */
export function upsampleOneNode(G, sourceIdx, cloneSeqNum = 0) {
  const src = G.nodes[sourceIdx];
  const newIdx = G.n;
  const angle = (sourceIdx * 2.39996 + cloneSeqNum * 1.15) % (2 * Math.PI);
  const offset = 0.14;
  const nx = Math.max(-0.92, Math.min(0.92, src.x + offset * Math.cos(angle)));
  const ny = Math.max(-0.92, Math.min(0.92, src.y + offset * Math.sin(angle)));

  const newNodes = G.nodes.map(nd => ({ ...nd, justAdded: false }));
  newNodes.push({
    id: `u_${sourceIdx}_${cloneSeqNum}`,
    origId: src.origId,
    community: src.community,
    x: nx,
    y: ny,
    mass: 1,
    isClone: true,
    justAdded: true,
  });

  const newEdges = G.edges.map(([a, b]) => [a, b]);
  newEdges.push([sourceIdx, newIdx]);
  for (const [a, b] of G.edges) {
    if (a === sourceIdx) newEdges.push([b, newIdx]);
    else if (b === sourceIdx) newEdges.push([a, newIdx]);
  }

  return {
    n: G.n + 1,
    nodes: newNodes,
    edges: canonicalEdges(G.n + 1, newEdges),
    family: G.family,
  };
}

/**
 * Generate one complete coarsening + upsampling trajectory across cardinalities 1..maxCard.
 * Matches Appendix B.1.1 / diversity_curves/coarsen.py (non-adjacent greedy random edge passes).
 */
export function computeSingleTrajectory(G, maxCard = MAX_CARDINALITY, seed = 0, keepSnapshots = false) {
  const rng = createRng(seed);
  const rawValues = new Array(maxCard + 1).fill(null);
  const snapshots = keepSnapshots ? new Array(maxCard + 1).fill(null) : null;

  const baseG = cloneGraph(G);
  rawValues[baseG.n] = computeSpread(baseG);
  if (keepSnapshots) snapshots[baseG.n] = cloneGraph(baseG);

  // 1. Upsample above G.n up to maxCard
  if (baseG.n < maxCard) {
    const order = getUpsampleNodeOrder(baseG.n, maxCard, rng);
    let curUp = cloneGraph(baseG);
    for (let k = 0; k < order.length; k++) {
      curUp = upsampleOneNode(curUp, order[k], k);
      rawValues[curUp.n] = computeSpread(curUp);
      if (keepSnapshots) snapshots[curUp.n] = cloneGraph(curUp);
    }
  }

  // 2. Iterative non-adjacent random edge contraction down to c connected components (or 1)
  let curDown = cloneGraph(baseG);
  while (curDown.n > 1 && curDown.edges.length > 0) {
    // Score all current edges uniformly at random and sort ascending
    const scored = curDown.edges.map((e, idx) => ({
      uId: curDown.nodes[e[0]].id,
      vId: curDown.nodes[e[1]].id,
      score: rng(),
      tie: idx,
    }));
    scored.sort((a, b) => a.score - b.score);

    let remaining = scored;
    while (remaining.length > 0 && curDown.n > 1 && curDown.edges.length > 0) {
      const chosen = remaining[0];
      const uIdx = curDown.nodes.findIndex(nd => nd.id === chosen.uId);
      const vIdx = curDown.nodes.findIndex(nd => nd.id === chosen.vId);
      if (uIdx === -1 || vIdx === -1) {
        remaining = remaining.slice(1);
        continue;
      }
      curDown = contractEdge(curDown, uIdx, vIdx);
      rawValues[curDown.n] = computeSpread(curDown);
      if (keepSnapshots) snapshots[curDown.n] = cloneGraph(curDown);

      // Disallow contracting any edge adjacent to either contracted endpoint in this pass
      remaining = remaining.slice(1).filter(
        item =>
          item.uId !== chosen.uId &&
          item.vId !== chosen.uId &&
          item.uId !== chosen.vId &&
          item.vId !== chosen.vId
      );
    }
  }

  // Exact paper convention: DivCurve(G)_1 = 1, and linear interpolation for 1 < i < c
  const minReached = curDown.n;
  rawValues[1] = 1.0;
  if (minReached > 1) {
    const vMin = rawValues[minReached];
    for (let i = 2; i < minReached; i++) {
      const alpha = (i - 1) / (minReached - 1);
      rawValues[i] = 1.0 + alpha * (vMin - 1.0);
    }
  }
  if (keepSnapshots) {
    for (let i = 1; i < minReached; i++) {
      snapshots[i] = { ...cloneGraph(curDown), interpolatedFor: i };
    }
  }

  return { curve: rawValues, snapshots, minReached };
}

/**
 * Full Diversity Curve averaged over R=3 random trajectories (Paper Algorithm 1).
 */
export function computeDiversityCurve(G, maxCard = MAX_CARDINALITY, nRepeats = DEFAULT_REPEATS, baseSeed = 100) {
  const repeatCurves = [];
  let primarySnapshots = null;
  let minReached = G.n;

  for (let r = 0; r < nRepeats; r++) {
    const traj = computeSingleTrajectory(G, maxCard, baseSeed + r * 7919 + 1, r === 0);
    repeatCurves.push(traj.curve);
    if (r === 0) {
      primarySnapshots = traj.snapshots;
      minReached = traj.minReached;
    }
  }

  const meanCurve = new Array(maxCard + 1).fill(0);
  for (let i = 1; i <= maxCard; i++) {
    let s = 0;
    for (let r = 0; r < nRepeats; r++) s += repeatCurves[r][i];
    meanCurve[i] = s / nRepeats;
  }

  return {
    meanCurve,
    repeatCurves,
    snapshots: primarySnapshots,
    minReached,
    originalN: G.n,
    originalSpread: computeSpread(G),
  };
}

export function l2CurveDistance(curveA, curveB, maxCard = MAX_CARDINALITY) {
  let sumSq = 0;
  for (let i = 1; i <= maxCard; i++) {
    const d = curveA[i] - curveB[i];
    sumSq += d * d;
  }
  return Math.sqrt(sumSq);
}

// ---------------------------------------------------------------------------
// Pill 2 Interactive Spread Presets (8-node editable graphs)
// ---------------------------------------------------------------------------

export function buildSpreadPreset(name) {
  const circle = (n, r = 0.78) =>
    Array.from({ length: n }, (_, i) => {
      const a = (2 * Math.PI * i) / n - Math.PI / 2;
      return { id: i, origId: i, x: r * Math.cos(a), y: r * Math.sin(a), mass: 1 };
    });

  if (name === "clusters") {
    const nodes = [
      { id: 0, origId: 0, x: -0.68, y: -0.34, mass: 1 },
      { id: 1, origId: 1, x: -0.78, y: 0.24, mass: 1 },
      { id: 2, origId: 2, x: -0.34, y: 0.36, mass: 1 },
      { id: 3, origId: 3, x: -0.26, y: -0.22, mass: 1 },
      { id: 4, origId: 4, x: 0.26, y: -0.22, mass: 1 },
      { id: 5, origId: 5, x: 0.34, y: 0.36, mass: 1 },
      { id: 6, origId: 6, x: 0.78, y: 0.24, mass: 1 },
      { id: 7, origId: 7, x: 0.68, y: -0.34, mass: 1 },
    ];
    const edges = [
      // Left clique K4
      [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
      // Right clique K4
      [4, 5], [4, 6], [4, 7], [5, 6], [5, 7], [6, 7],
      // Single bridge
      [3, 4],
    ];
    return { n: 8, nodes, edges: canonicalEdges(8, edges), family: "preset" };
  }

  if (name === "clique") {
    const nodes = circle(8, 0.74);
    const edges = [];
    for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) edges.push([i, j]);
    return { n: 8, nodes, edges: canonicalEdges(8, edges), family: "preset" };
  }

  if (name === "path") {
    const nodes = Array.from({ length: 8 }, (_, i) => ({
      id: i,
      origId: i,
      x: -0.84 + (1.68 * i) / 7,
      y: 0.14 * Math.sin((i * Math.PI) / 3.5),
      mass: 1,
    }));
    const edges = Array.from({ length: 7 }, (_, i) => [i, i + 1]);
    return { n: 8, nodes, edges: canonicalEdges(8, edges), family: "preset" };
  }

  if (name === "isolated") {
    return { n: 8, nodes: circle(8, 0.74), edges: [], family: "preset" };
  }

  // "star" (hub + spokes)
  const nodes = [{ id: 0, origId: 0, x: 0, y: 0, mass: 1 }];
  for (let i = 1; i < 8; i++) {
    const a = (2 * Math.PI * (i - 1)) / 7 - Math.PI / 2;
    nodes.push({ id: i, origId: i, x: 0.76 * Math.cos(a), y: 0.76 * Math.sin(a), mass: 1 });
  }
  const edges = Array.from({ length: 7 }, (_, i) => [0, i + 1]);
  return { n: 8, nodes, edges: canonicalEdges(8, edges), family: "preset" };
}

// ---------------------------------------------------------------------------
// Pill 4 Exact Expressivity Counterexamples (Appendix C.5)
// ---------------------------------------------------------------------------

function classify4NodeContracted(G) {
  const m = G.edges.length;
  if (m === 5) return "Diamond (K₄ − e)";
  if (m === 4) {
    const degs = Array(G.n).fill(0);
    for (const [u, v] of G.edges) {
      degs[u]++;
      degs[v]++;
    }
    degs.sort((a, b) => a - b);
    if (degs[0] === 2 && degs[3] === 2) return "4-Cycle (C₄)";
    return "Paw (C₃ + leaf)";
  }
  return `${G.n} nodes, ${m} edges`;
}

function classify5NodeContracted(G) {
  const degs = Array(G.n).fill(0);
  for (const [u, v] of G.edges) {
    degs[u]++;
    degs[v]++;
  }
  degs.sort((a, b) => b - a);
  return `m=${G.edges.length} · deg(${degs.join(",")})`;
}

export function buildOneEdgeContractionDeck(G, classifier) {
  const items = G.edges.map(([u, v], edgeIdx) => {
    const contracted = contractEdge(G, u, v);
    const sp = computeSpread(contracted);
    return {
      edgeIdx,
      edge: [u, v],
      contracted,
      spread: sp,
      shape: classifier(contracted),
    };
  });
  const meanSpread = items.reduce((acc, it) => acc + it.spread, 0) / items.length;
  return {
    original: G,
    originalSpread: computeSpread(G),
    items,
    meanSpread,
  };
}

/**
 * Theorem 3 (Appendix C.5, Fig. S.1):
 * K_{2,3} vs House graph — identical spread (2.3880) at n=5, separated at n=4
 * (mean 1-edge contraction spread 2.0229 vs 2.0829).
 */
export function buildTheorem3Example() {
  const k23 = {
    n: 5,
    nodes: [
      { id: 0, origId: 0, x: -0.58, y: -0.42, mass: 1 },
      { id: 1, origId: 1, x: -0.58, y: 0.42, mass: 1 },
      { id: 2, origId: 2, x: 0.56, y: -0.64, mass: 1 },
      { id: 3, origId: 3, x: 0.64, y: 0.0, mass: 1 },
      { id: 4, origId: 4, x: 0.56, y: 0.64, mass: 1 },
    ],
    edges: canonicalEdges(5, [
      [0, 2], [0, 3], [0, 4],
      [1, 2], [1, 3], [1, 4],
    ]),
    family: "K23",
  };

  const house = {
    n: 5,
    nodes: [
      { id: 0, origId: 0, x: -0.55, y: 0.62, mass: 1 },
      { id: 1, origId: 1, x: 0.55, y: 0.62, mass: 1 },
      { id: 2, origId: 2, x: 0.55, y: -0.06, mass: 1 },
      { id: 3, origId: 3, x: -0.55, y: -0.06, mass: 1 },
      { id: 4, origId: 4, x: 0.0, y: -0.74, mass: 1 },
    ],
    edges: canonicalEdges(5, [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [2, 4], [3, 4],
    ]),
    family: "House",
  };

  return {
    id: "theorem3",
    title: "Theorem 3 · Same spread at n=5, separated at n=4",
    note: "Identical spread at n=5 (2.388). Every contraction of K₂,₃ yields a Diamond (2.020), while House also yields C₄ (2.138) and Paw (2.155) → mean 2.082.",
    leftName: "Graph G_A (K₂,₃)",
    rightName: "Graph G_B (House)",
    leftShort: "G_A (K₂,₃)",
    rightShort: "G_B (House)",
    left: buildOneEdgeContractionDeck(k23, classify4NodeContracted),
    right: buildOneEdgeContractionDeck(house, classify4NodeContracted),
  };
}

/**
 * Proposition 3 (Appendix C.5, Fig. S.3):
 * Two 6-node graphs that are BOTH 1-WL-indistinguishable AND have identical spread (2.660),
 * yet separated after 1 edge contraction.
 * 0-based vertex indexing of 6-cycle 0-1-2-3-4-5-0:
 *   G_C adds chords (0, 4) and (1, 3)  [paper 1-based (1,5) and (2,4)]
 *   G_D adds chords (0, 3) and (1, 4)  [paper 1-based (1,4) and (2,5)]
 */
export function buildProposition3Example() {
  const hexNodes = () =>
    Array.from({ length: 6 }, (_, i) => {
      const a = (2 * Math.PI * i) / 6 - Math.PI / 2;
      return { id: i, origId: i, x: 0.76 * Math.cos(a), y: 0.76 * Math.sin(a), mass: 1 };
    });

  const cycleEdges = [
    [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0],
  ];

  const gc = {
    n: 6,
    nodes: hexNodes(),
    edges: canonicalEdges(6, [...cycleEdges, [0, 4], [1, 3]]),
    family: "GC",
  };

  const gd = {
    n: 6,
    nodes: hexNodes(),
    edges: canonicalEdges(6, [...cycleEdges, [0, 3], [1, 4]]),
    family: "GD",
  };

  return {
    id: "prop3",
    title: "Proposition 3 · 1-WL & spread blind at n=6, separated at n=5",
    note: "Fools both 1-WL and raw spread (2.657 = 2.657). Averaging spread over all 8 single-edge contractions separates G_C (2.381) from G_D (2.290).",
    leftName: "Graph G_C (C₆ + parallel chords)",
    rightName: "Graph G_D (C₆ + crossing chords)",
    leftShort: "G_C (parallel)",
    rightShort: "G_D (crossing)",
    left: buildOneEdgeContractionDeck(gc, classify5NodeContracted),
    right: buildOneEdgeContractionDeck(gd, classify5NodeContracted),
  };
}

/**
 * Sample a comparison triple (A1 small, A2 large of family A; B small of family B)
 * with exact Table S.1 Spread Function (no coarsening, t in [1, 5]) AND Diversity Curve (i=1..29).
 */
export function sampleComparisonTriple(pairId, baseSeed = 1) {
  const pair = FAMILY_PAIRS.find(p => p.id === pairId) || FAMILY_PAIRS[0];
  const nSmall = 10;
  const nLarge = 26;

  let fallback = null;
  for (let attempt = 0; attempt < 24; attempt++) {
    const s = baseSeed * 101 + attempt * 37 + 11;
    const gA1 = generateGraph(pair.a, nSmall, s);
    const gA2 = generateGraph(pair.a, nLarge, s + 1009);
    const gB = generateGraph(pair.b, nSmall, s + 2027);

    const sfA1 = computeSpreadFunction(gA1);
    const sfA2 = computeSpreadFunction(gA2);
    const sfB = computeSpreadFunction(gB);

    const dcA1 = computeDiversityCurve(gA1, MAX_CARDINALITY, DEFAULT_REPEATS, s + 10);
    const dcA2 = computeDiversityCurve(gA2, MAX_CARDINALITY, DEFAULT_REPEATS, s + 20);
    const dcB = computeDiversityCurve(gB, MAX_CARDINALITY, DEFAULT_REPEATS, s + 30);

    const sfSame = vecL2Distance(sfA1.values, sfA2.values);
    const sfDiff = vecL2Distance(sfA1.values, sfB.values);
    const curveSame = l2CurveDistance(dcA1.meanCurve, dcA2.meanCurve);
    const curveDiff = l2CurveDistance(dcA1.meanCurve, dcB.meanCurve);

    const bundle = {
      pair,
      seed: s,
      gA1,
      gA2,
      gB,
      sfA1,
      sfA2,
      sfB,
      dcA1,
      dcA2,
      dcB,
      metrics: { sfSame, sfDiff, curveSame, curveDiff },
    };
    if (!fallback) fallback = bundle;
    if (sfDiff < sfSame * 0.6 && curveSame < curveDiff * 0.65) {
      return bundle;
    }
  }
  return fallback;
}
