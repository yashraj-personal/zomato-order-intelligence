import sharp from "sharp";
import path from "node:path";
import { mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const output = fileURLToPath(new URL("../public/icons/", import.meta.url));
const svg = Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><rect width="512" height="512" rx="112" fill="#e23744"/><text x="256" y="354" text-anchor="middle" font-family="Arial,sans-serif" font-size="360" font-weight="800" fill="#fff">Z</text></svg>');

await mkdir(output, { recursive: true });

for (const [name, size] of [
  ["icon-192.png", 192],
  ["icon-512.png", 512],
  ["apple-touch-icon.png", 180],
  ["favicon-32.png", 32],
]) {
  await sharp(svg).resize(size, size).png().toFile(path.join(output, name));
}
await sharp(svg).resize(512, 512).png().toFile(path.join(output, "icon-maskable-512.png"));
