/**
 * Automated verification of explainer/math.js against exact Appendix C closed-form
 * formulas and invariants from Diversity Curves (arXiv:2605.06466v2).
 *
 * Run: node explainer/test_math.mjs
 */

import assert from "node:assert/strict";
import {
  MAX_CARDINALITY,
  buildProposition3Example,
  buildSpreadPreset,
  buildTheorem3Example,
  canonicalEdges,
  computeDiversityCurve,
  computeSpread,
  connectedComponents,
  contractEdge,
  createRng,
  generateGraph,
  getUpsampleNodeOrder,
  l2CurveDistance,
  sampleComparisonTriple,
  spreadDetails,
  upsampleOneNode,
} from "./math.js";

function approx(actual, expected, tol = 1e-10, msg = "") {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg} expected ${expected}, got ${actual} (diff ${Math.abs(actual - expected)})`
  );
}

function makeSimpleGraph(n, edges) {
  return {
    n,
    nodes: Array.from({ length: n }, (_, i) => ({ id: i, origId: i, x: 0, y: 0, mass: 1 })),
    edges: canonicalEdges(n, edges),
  };
}

// 1. Analytical Appendix C values (Theorem 2, Prop 2, Theorem 3, Prop 3)
{
  // Single vertex -> 1.0
  approx(computeSpread(makeSimpleGraph(1, [])), 1.0, 1e-12, "K1");

  // c isolated vertices -> c (Theorem 2)
  for (const c of [2, 3, 5]) {
    approx(computeSpread(makeSimpleGraph(c, [])), c, 1e-12, `empty_${c}`);
  }

  // c+1 vertices with 1 edge -> c - 1 + 2 / (1 + e^-1)
  const gEdge = makeSimpleGraph(4, [[0, 1]]);
  approx(computeSpread(gEdge), 2 + 2 / (1 + Math.exp(-1)), 1e-12, "Theorem 2 c+1");

  // Prop 2: C6 vs C3 disjoint union C3
  const c6 = makeSimpleGraph(6, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]]);
  const c3u = makeSimpleGraph(6, [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]]);
  const expC6 = 6 / (1 + 2 * Math.exp(-1) + 2 * Math.exp(-2) + Math.exp(-3));
  const expC3u = 6 / (1 + 2 * Math.exp(-1));
  approx(computeSpread(c6), expC6, 1e-12, "C6");
  approx(computeSpread(c3u), expC3u, 1e-12, "C3 u C3");

  // Theorem 3: K_{2,3} vs House
  const th3 = buildTheorem3Example();
  const expHouse =
    2 / (1 + 3 * Math.exp(-1) + Math.exp(-2)) +
    3 / (1 + 2 * Math.exp(-1) + 2 * Math.exp(-2));
  approx(th3.left.originalSpread, expHouse, 1e-12, "K_{2,3} spread");
  approx(th3.right.originalSpread, expHouse, 1e-12, "House spread");

  const expDiamond =
    2 / (1 + 2 * Math.exp(-1) + Math.exp(-2)) +
    2 / (1 + 3 * Math.exp(-1));
  const expC4 = 4 / (1 + 2 * Math.exp(-1) + Math.exp(-2));
  const expPaw =
    1 / (1 + Math.exp(-1) + 2 * Math.exp(-2)) +
    2 / (1 + 2 * Math.exp(-1) + Math.exp(-2)) +
    1 / (1 + 3 * Math.exp(-1));
  const expHouseMean = (3 * expDiamond + 2 * expC4 + 1 * expPaw) / 6;

  approx(th3.left.meanSpread, expDiamond, 1e-12, "K_{2,3} mean 1-edge contraction");
  approx(th3.right.meanSpread, expHouseMean, 1e-12, "House mean 1-edge contraction");
  assert.ok(th3.right.meanSpread > th3.left.meanSpread + 0.05, "House separates from K23 at n=4");

  // Proposition 3: 1-WL and spread-indistinguishable 6-node graphs
  const pr3 = buildProposition3Example();
  const expProp3 =
    2 / (1 + 2 * Math.exp(-1) + 2 * Math.exp(-2) + Math.exp(-3)) +
    4 / (1 + 3 * Math.exp(-1) + 2 * Math.exp(-2));
  approx(pr3.left.originalSpread, expProp3, 1e-12, "Prop 3 G_C spread");
  approx(pr3.right.originalSpread, expProp3, 1e-12, "Prop 3 G_D spread");
  assert.ok(
    Math.abs(pr3.left.meanSpread - pr3.right.meanSpread) > 1e-3,
    `Prop 3 graphs must separate after 1 edge contraction (${pr3.left.meanSpread} vs ${pr3.right.meanSpread})`
  );
  console.log(
    `[PASS] Appendix C analytical values (Thm 3: ${th3.left.meanSpread.toFixed(4)} vs ${th3.right.meanSpread.toFixed(4)}; Prop 3: ${pr3.left.meanSpread.toFixed(4)} vs ${pr3.right.meanSpread.toFixed(4)})`
  );
}

// 2. Balanced upsampling & connected-component preservation + interpolation invariants
{
  const g2c = makeSimpleGraph(6, [[0, 1], [1, 2], [3, 4], [4, 5]]); // 2 connected components
  const rng = createRng(42);
  const order = getUpsampleNodeOrder(6, 15, rng);
  assert.equal(order.length, 9);
  const counts = new Array(6).fill(0);
  for (const idx of order) counts[idx]++;
  assert.ok(Math.max(...counts) - Math.min(...counts) <= 1, "Balanced upsampling counts");

  let gUp = g2c;
  for (let k = 0; k < order.length; k++) gUp = upsampleOneNode(gUp, order[k], k);
  assert.equal(gUp.n, 15);
  assert.equal(connectedComponents(gUp).length, 2, "Upsampling preserves connected components");

  const dc = computeDiversityCurve(g2c, 12, 3, 7);
  approx(dc.meanCurve[1], 1.0, 1e-12, "DivCurve[1] == 1");
  approx(dc.meanCurve[2], 2.0, 1e-12, "DivCurve[2] == 2 for 2 components");
  for (let i = 1; i <= 12; i++) {
    assert.ok(Number.isFinite(dc.meanCurve[i]) && dc.meanCurve[i] >= 1.0 && dc.meanCurve[i] <= i + 1e-9);
    assert.ok(dc.snapshots[i] !== null);
  }

  // Edge contraction preserves connected components & eliminates self-loops
  const gCon = contractEdge(g2c, 0, 1);
  assert.equal(gCon.n, 5);
  assert.equal(connectedComponents(gCon).length, 2);
  console.log("[PASS] Upsampling, contraction, and Theorem 2 interpolation invariants");
}

// 3. Presets & per-node effective weight bounds
{
  for (const preset of ["clusters", "clique", "path", "isolated", "star"]) {
    const g = buildSpreadPreset(preset);
    const det = spreadDetails(g);
    const sumW = det.weights.reduce((a, b) => a + b, 0);
    approx(sumW, det.spread, 1e-12, `sum weights == spread (${preset})`);
    for (const w of det.weights) {
      assert.ok(w > 0 && w <= 1.0 + 1e-12, `weight in (0, 1] (${preset})`);
    }
  }
  console.log("[PASS] Spread presets and per-node weight decomposition");
}

// 4. All 4 Appendix D.2.1 random graph families & comparison triples
{
  for (const fam of ["ER", "RP", "SBM", "RG"]) {
    const g = generateGraph(fam, 18, 123);
    assert.equal(g.n, 18);
    const dc = computeDiversityCurve(g, MAX_CARDINALITY, 3, 456);
    assert.equal(dc.meanCurve.length, MAX_CARDINALITY + 1);
    assert.ok(Number.isFinite(l2CurveDistance(dc.meanCurve, dc.meanCurve)));
    approx(l2CurveDistance(dc.meanCurve, dc.meanCurve), 0, 1e-12, "self L2 distance == 0");
  }

  for (const pairId of ["ER-RG", "RP-RG", "ER-SBM", "RP-SBM"]) {
    const triple = sampleComparisonTriple(pairId, 1);
    assert.equal(triple.gA1.n, 10);
    assert.equal(triple.gA2.n, 26);
    assert.equal(triple.gB.n, 10);
    assert.equal(triple.sfA1.values.length, 20);
    assert.ok(
      triple.metrics.sfDiff < triple.metrics.sfSame,
      `${pairId}: Spread Function should be fooled by size (sfDiff ${triple.metrics.sfDiff} < sfSame ${triple.metrics.sfSame})`
    );
    assert.ok(
      triple.metrics.curveSame < triple.metrics.curveDiff,
      `${pairId}: Diversity Curve should group by family (curveSame ${triple.metrics.curveSame} < curveDiff ${triple.metrics.curveDiff})`
    );
  }
  console.log("[PASS] Appendix D.2.1 generators, Spread Function Size Trap, and Diversity Curve recovery");
}

console.log("ALL EXPLAINER MATH TESTS PASSED.");
