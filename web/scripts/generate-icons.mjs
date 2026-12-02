import sharp from "sharp";
import path from "node:path";
import { mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const output = path.resolve(here, "../public/icons");
const red = "#df1c2f";
const whiteMark = "<circle cx='256' cy='256' r='148' fill='none' stroke='white' stroke-width='26'/><path d='M174 180h164v40H220v38h102v40H220v42h118v40H174z' fill='white'/>";

await mkdir(output, { recursive: true });

function iconSvg(size, maskable = false) {
  const markScale = maskable ? "translate(0 0) scale(.78) translate(72 72)" : "";
  return Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 512 512"><rect width="512" height="512" rx="112" fill="${red}"/><g transform="${markScale}">${whiteMark}</g></svg>`);
}

for (const [name, size, maskable] of [
  ["icon-192.png", 192, false],
  ["icon-512.png", 512, false],
  ["icon-maskable-512.png", 512, true],
  ["apple-touch-icon.png", 180, false],
  ["favicon-32.png", 32, false],
]) {
  await sharp(iconSvg(size, maskable)).png().toFile(path.join(output, name));
}
