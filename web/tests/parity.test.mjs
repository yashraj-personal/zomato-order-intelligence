import test from "node:test";
import { verifyParity } from "./parity.mjs";

test("TypeScript ETA and cancellation outputs match all 200 Python fixtures", () => {
  verifyParity();
});
