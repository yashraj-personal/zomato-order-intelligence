import sharp from "sharp";
import path from "node:path";
import { mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const source = path.resolve(here, "../public/brand/icon.webp");
const output = path.resolve(here, "../public/icons");
const red = { r: 223, g: 28, b: 47, alpha: 1 };

await mkdir(output, { recursive: true });

for (const [name, size] of [
  ["icon-192.png", 192],
  ["icon-512.png", 512],
  ["apple-touch-icon.png", 180],
  ["favicon-32.png", 32],
]) {
  await sharp(source).resize(size, size, { fit: "cover" }).png().toFile(path.join(output, name));
}

const size = 512;
const innerSize = Math.round(size * 0.78);
const padding = Math.floor((size - innerSize) / 2);
const mark = await sharp(source).resize(innerSize, innerSize, { fit: "cover" }).png().toBuffer();
await sharp({ create: { width: size, height: size, channels: 4, background: red } })
  .composite([{ input: mark, left: padding, top: padding }])
  .png()
  .toFile(path.join(output, "icon-maskable-512.png"));
