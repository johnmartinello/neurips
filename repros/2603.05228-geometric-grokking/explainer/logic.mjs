// Pure helpers shared by the page (app.mjs) and the Node test (test_explainer.mjs). No DOM access here.

export const COND_LABEL = {
  ln_wd1: "LayerNorm, weight decay 1",
  sphere_bounded_wd0: "Sphere, λ=0, normalised output head",
  sphere_rawhead_wd1: "Sphere, λ=1, raw output head (authors' code)",
  sphere_bounded_wd1: "Sphere, λ=1, normalised output head (paper text)",
  sphere_rawhead_wd0: "Sphere, λ=0, raw output head",
};
export const CONDITION_ORDER = ["ln_wd1", "sphere_bounded_wd0", "sphere_rawhead_wd1", "sphere_bounded_wd1", "sphere_rawhead_wd0"];
export const COARSE_EVERY = 1000;
export const HORIZON = 20000;

export function uniformWeights(n) {
  return Array.from({ length: n }, () => 1 / n);
}

// The paper's evaluation grid: every 1,000 epochs plus the final epoch.
export function coarse(curve, horizon = HORIZON) {
  const keep = [];
  curve.epoch.forEach((e, i) => {
    if (e % COARSE_EVERY === 0 || e === horizon - 1) keep.push(i);
  });
  return { epoch: keep.map((i) => curve.epoch[i]), train: keep.map((i) => curve.train[i]), test: keep.map((i) => curve.test[i]) };
}

export function firstAtOrAbove(epochs, values, threshold) {
  for (let i = 0; i < epochs.length; i++) if (values[i] >= threshold) return epochs[i];
  return null;
}

export function curvesFor(curves, condition, attention) {
  return curves.filter((c) => c.condition === condition && c.attention === attention).sort((a, b) => a.seed - b.seed);
}

export function attentionsFor(curves, condition) {
  return ["uniform", "learned"].filter((a) => curves.some((c) => c.condition === condition && c.attention === a));
}

const fmt = (e) => (e === null || e === undefined ? "never (within 20,000 epochs)" : `epoch ${e.toLocaleString("en-US")}`);
export const pct = (x, d = 2) => (x === null || x === undefined ? "–" : `${(100 * x).toFixed(d)}%`);

export function describe(curve) {
  const m = curve.markers;
  const parts = [`Training accuracy reaches 99% at ${fmt(m.train_99)}.`];
  parts.push(m.onset === null ? "Test accuracy never shows a clear rise." : `Test accuracy starts rising at ${fmt(m.onset)}`);
  if (m.onset !== null) parts[1] += ` and reaches 99% at ${fmt(m.test_99)}.`;
  if (m.train_99 !== null && m.onset !== null) {
    const lag = m.onset - m.train_99;
    parts.push(lag <= 0 ? "The test rise begins before the training set is memorised." : `The test rise begins ${lag.toLocaleString("en-US")} epochs after the training set is memorised.`);
  }
  parts.push(`Peak on the paper's 1,000-epoch grid: ${pct(curve.grid_peak)}; final: ${pct(curve.final)}.`);
  return parts.join(" ");
}

export function scaleLinear([d0, d1], [r0, r1]) {
  const k = (r1 - r0) / (d1 - d0 || 1);
  return (x) => r0 + (x - d0) * k;
}

export function pathFor(epochs, values, sx, sy, xmax) {
  let d = "";
  for (let i = 0; i < epochs.length; i++) {
    if (epochs[i] > xmax) break;
    d += `${d ? "L" : "M"}${sx(epochs[i]).toFixed(1)},${sy(values[i]).toFixed(1)}`;
  }
  return d;
}

// Nearest logged point on a curve to a target epoch (used by the interactive hover scrubber).
export function nearestPoint(curve, targetEpoch, xmax = HORIZON) {
  let best = -1;
  let bestDist = Infinity;
  for (let i = 0; i < curve.epoch.length; i++) {
    const e = curve.epoch[i];
    if (e > xmax) break;
    const dist = Math.abs(e - targetEpoch);
    if (dist < bestDist) {
      bestDist = dist;
      best = i;
    }
  }
  if (best < 0) return null;
  return { index: best, epoch: curve.epoch[best], train: curve.train[best], test: curve.test[best] };
}

// Average attention weights across heads ([head][key] -> [key]).
export function meanHeads(headMatrix) {
  if (!headMatrix || !headMatrix.length) return uniformWeights(3);
  const k = headMatrix[0].length;
  return Array.from({ length: k }, (_, j) => headMatrix.reduce((acc, h) => acc + h[j], 0) / headMatrix.length);
}

// Resolve horizontal label overlaps for vertical marker tags (returns adjusted x positions).
export function spaceMarkerLabels(items, minGap = 78, lo = 0, hi = 1200) {
  const sorted = items.map((it, idx) => ({ ...it, idx, lx: it.x })).sort((a, b) => a.x - b.x);
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i].lx - sorted[i - 1].lx < minGap) sorted[i].lx = sorted[i - 1].lx + minGap;
  }
  if (sorted.length && sorted[sorted.length - 1].lx > hi) {
    const shift = sorted[sorted.length - 1].lx - hi;
    for (const s of sorted) s.lx = Math.max(lo, s.lx - shift);
  }
  return sorted;
}
