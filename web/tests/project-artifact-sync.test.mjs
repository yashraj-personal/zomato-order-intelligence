import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import cancelModel from "../src/server/artifacts/cancel_model.json" with { type: "json" };
import sharedFeatures from "../src/server/artifacts/shared_features.json" with { type: "json" };
import etaModel from "../src/server/artifacts/eta_model.json" with { type: "json" };
import parity from "./fixtures/parity.json" with { type: "json" };
import partEDrift from "../../reports/partE_drift_results.json" with { type: "json" };
import threshold from "../../models/cancel_threshold.json" with { type: "json" };
import { anomalyResults, driftResults, recommenderResults } from "../src/lib/insights-data.ts";

const partCReport = readFileSync(new URL("../../reports/partC_customer_intelligence.md", import.meta.url), "utf8");

function modelHash(path) {
  return `sha256:${createHash("sha256").update(readFileSync(new URL(path, import.meta.url))).digest("hex")}`;
}

function closeTo(actual, expected, tolerance = 0.00000051) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} differs from ${expected}`);
}

test("Vercel model replicas and threshold match the saved Python artifacts", () => {
  assert.equal(etaModel.version, modelHash("../../models/eta_pipeline.joblib"));
  assert.equal(cancelModel.version, modelHash("../../models/cancel_pipeline.joblib"));
  assert.equal(sharedFeatures.threshold.threshold, threshold.threshold);
  assert.equal(parity.threshold, threshold.threshold);
  assert.equal(parity.rows.length, 200);
});

test("saved insights display the current Part C anomaly and recommender results", () => {
  const labels = {
    "Z-score": "Z-score",
    IQR: "IQR",
    "Isolation Forest": "Isolation Forest (0.01)",
  };
  for (const result of anomalyResults) {
    const row = partCReport.split(/\r?\n/).find((line) => line.startsWith(`| ${labels[result.method]} |`));
    assert.ok(row, `Missing ${result.method} row in current Part C report`);
    const cells = row.split("|").slice(1, -1).map((cell) => cell.trim());
    assert.equal(cells.length, 7);
    assert.equal(result.flagged, Number(cells[1]));
    assert.equal(result.truePositives, Number(cells[2]));
    assert.equal(result.falsePositives, Number(cells[3]));
    closeTo(result.precision, Number(cells[4]), 0.000051);
    closeTo(result.recall, Number(cells[5]), 0.000051);
    closeTo(result.f1, Number(cells[6]), 0.000051);
  }

  const recommender = partCReport.match(/Global mean RMSE=([0-9.]+); item-based RMSE=([0-9.]+)/);
  assert.ok(recommender, "Missing recommender metrics in current Part C report");
  closeTo(recommenderResults.globalMeanRmse, Number(recommender[1]), 0.00000051);
  closeTo(recommenderResults.itemBasedRmse, Number(recommender[2].replace(/\.$/, "")), 0.00000051);
});

test("saved drift summary matches the current Part E report", () => {
  closeTo(driftResults.normalMaximumPsi, Math.max(...partEDrift.normal.map((row) => row.psi)));
  closeTo(driftResults.shiftedDistancePsi, partEDrift.shifted.find((row) => row.feature === "distance_km").psi);
  closeTo(driftResults.shiftedWeatherPsi, partEDrift.shifted.find((row) => row.feature === "weather").psi);
});
