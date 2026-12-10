// Node test for the explainer: pure helpers, and consistency of the exported data with the Python analysis.
//   node explainer/test_explainer.mjs
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { coarse, curvesFor, describe, firstAtOrAbove, meanHeads, nearestPoint, pathFor, scaleLinear, spaceMarkerLabels, uniformWeights } from "./logic.mjs";

const here = dirname(fileURLToPath(import.meta.url));
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log(`ok - ${name}`); };

test("uniform attention weights are exactly 1/3", () => {
  const w = uniformWeights(3);
  assert.deepEqual(w, [1 / 3, 1 / 3, 1 / 3]);
  assert.equal(w.reduce((a, b) => a + b, 0), 1);
});

test("coarse grid keeps multiples of 1,000 and the final epoch", () => {
  const epoch = [0, 50, 1000, 1950, 2000, 19950, 19999];
  const c = coarse({ epoch, train: epoch.map(() => 1), test: epoch.map((e) => e / 20000) });
  assert.deepEqual(c.epoch, [0, 1000, 2000, 19999]);
});

test("threshold, scales and paths", () => {
  assert.equal(firstAtOrAbove([0, 5, 10], [0.5, 0.99, 1], 0.99), 5);
  assert.equal(firstAtOrAbove([0, 5], [0.5, 0.9], 0.99), null);
  const sx = scaleLinear([0, 100], [10, 110]);
  assert.equal(sx(50), 60);
  assert.equal(pathFor([0, 50, 200], [0, 1, 1], sx, (y) => y, 100), "M10.0,0.0L60.0,1.0");
});

test("caption describes markers", () => {
  const txt = describe({ markers: { train_99: 400, onset: 300, test_99: 900 }, grid_peak: 1, final: 1 });
  assert.match(txt, /before the training set is memorised/);
  assert.match(txt, /100\.00%/);
});

test("scrubber nearestPoint, head averaging, and label spacing", () => {
  const pt = nearestPoint({ epoch: [0, 50, 100], train: [0.1, 0.8, 1.0], test: [0.01, 0.2, 0.9] }, 62, 100);
  assert.equal(pt.epoch, 50);
  assert.equal(pt.test, 0.2);
  const avg = meanHeads([[0.2, 0.6, 0.2], [0.4, 0.4, 0.2]]);
  assert.ok(Math.abs(avg[0] - 0.3) < 1e-12 && Math.abs(avg[1] - 0.5) < 1e-12);
  const spaced = spaceMarkerLabels([{ x: 100 }, { x: 110 }], 80, 0, 500);
  assert.ok(spaced[1].lx - spaced[0].lx >= 80);
});

const curvesPath = join(here, "data", "curves.json");
if (existsSync(curvesPath)) {
  const { curves } = JSON.parse(readFileSync(curvesPath, "utf8"));
  test(`exported curves agree with the Python markers (${curves.length} curves)`, () => {
    assert.ok(curves.length > 0);
    for (const c of curves) {
      assert.equal(c.epoch.length, c.train.length);
      assert.equal(c.epoch.length, c.test.length);
      for (const [key, series] of [["test_99", c.test], ["train_99", c.train]]) {
        const e = c.markers[key];
        const first = firstAtOrAbove(c.epoch, series, 0.99);
        if (e === null) {
          assert.equal(first, null, `${c.condition}/${c.attention}/s${c.seed} ${key}`);
        } else {
          // The exported epochs are a subset of the 5-epoch grid that always contains the marker epoch.
          assert.equal(first, e, `${c.condition}/${c.attention}/s${c.seed} ${key}`);
        }
      }
      if (c.markers.onset !== null) {
        const i = c.epoch.indexOf(c.markers.onset);
        assert.ok(i >= 0 && c.test[i] >= 0.1 - 1e-9, "onset is a logged point with test acc >= 10%");
      }
    }
    assert.ok(curvesFor(curves, "ln_wd1", "uniform").length > 0);
  });
}

const summaryPath = join(here, "data", "summary.json");
if (existsSync(summaryPath)) {
  const s = JSON.parse(readFileSync(summaryPath, "utf8"));
  const resultsPath = join(here, "..", "results.json");
  if (existsSync(resultsPath)) {
    const r = JSON.parse(readFileSync(resultsPath, "utf8"));
    test("summary chips match results.json", () => {
      assert.equal(s.verdict, r.verdict);
      for (const row of s.rows) assert.equal(`${row.ours_success}/${row.ours_n}`, r.measured[row.condition].success_100);
    });
  }
}

const extPath = join(here, "data", "ext100k.json");
if (existsSync(extPath)) {
  const { curves: ext } = JSON.parse(readFileSync(extPath, "utf8"));
  test(`ext100k curves exported cleanly (${ext.length} seeds)`, () => {
    assert.equal(ext.length, 10);
    for (const c of ext) {
      assert.equal(c.epoch.length, c.test.length);
      if (c.test_99 !== null) assert.equal(firstAtOrAbove(c.epoch, c.test, 0.99), c.test_99);
    }
  });
}
console.log(`${passed} tests passed`);
