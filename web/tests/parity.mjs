import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { predictCancellation, predictEta } from "../src/server/prediction.ts";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/parity.json", import.meta.url), "utf8"));

export function verifyParity() {
  assert.equal(fixture.rows.length, 200, "parity fixture must contain exactly 200 rows");
  for (const [index, row] of fixture.rows.entries()) {
    const eta = predictEta(row.input).eta_minutes;
    const cancellation = predictCancellation(row.input);
    assert.ok(Math.abs(eta - row.eta_minutes) <= 1e-8, `ETA parity failed for row ${index + 1}: ${eta} vs ${row.eta_minutes}`);
    assert.ok(Math.abs(cancellation.cancellation_probability - row.cancellation_probability) <= 1e-8,
      `cancellation parity failed for row ${index + 1}: ${cancellation.cancellation_probability} vs ${row.cancellation_probability}`);
    assert.equal(cancellation.flag, row.cancellation_probability >= fixture.threshold, `cancel flag parity failed for row ${index + 1}`);
  }
  return fixture.rows.length;
}
