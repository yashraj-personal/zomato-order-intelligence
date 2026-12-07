import { verifyParity } from "../tests/parity.mjs";

const rows = verifyParity();
console.log(`Model parity passed for ${rows} rows (ETA and cancellation probability tolerance 1e-8).`);
