import { spawnSync } from "node:child_process";
import { cpSync, mkdtempSync, mkdirSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const webRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const outputPath = path.join(webRoot, "out");

const tempRoot = mkdtempSync(path.join(webRoot, ".zoi-static-build-"));
const nextCli = path.join(tempRoot, "node_modules", "next", "dist", "bin", "next");
try {
  for (const name of ["public", "next.config.ts", "next-env.d.ts", "package.json", "postcss.config.mjs", "tsconfig.json"]) {
    cpSync(path.join(webRoot, name), path.join(tempRoot, name), { recursive: true });
  }
  cpSync(path.join(webRoot, "src"), path.join(tempRoot, "src"), {
    recursive: true,
    filter(source) {
      const relative = path.relative(webRoot, source).split(path.sep).join("/");
      return relative !== "src/app/api" && !relative.startsWith("src/app/api/");
    },
  });
  cpSync(path.join(webRoot, "node_modules"), path.join(tempRoot, "node_modules"), { recursive: true });
  const result = spawnSync(process.execPath, [nextCli, "build", tempRoot], {
    cwd: tempRoot,
    stdio: "inherit",
    env: { ...process.env, NODE_ENV: "production", NEXT_TELEMETRY_DISABLED: "1", ZOI_STATIC_EXPORT: "1" },
  });
  if (result.error) throw result.error;
  if (result.status !== 0) process.exitCode = result.status ?? 1;
  else {
    mkdirSync(outputPath, { recursive: true });
    cpSync(path.join(tempRoot, "out"), outputPath, { recursive: true, force: true });
    console.log("Static export written to web/out.");
  }
} finally {
  try { rmSync(tempRoot, { recursive: true, force: true }); } catch { /* The build result is already complete. */ }
}
