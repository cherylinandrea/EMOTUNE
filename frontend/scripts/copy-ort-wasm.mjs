// Copies onnxruntime-web's .wasm/.mjs runtime files from node_modules into
// public/ort/, so the browser can fetch them as static assets at /ort/...
// ONNX Runtime Web does not bundle these into your JS bundle automatically
// with Next.js, so this must be run once after `npm install` (wire it up as
// a "postinstall" script in package.json — see docs/step-03-...-performance.md).

import { cpSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const projectRoot = join(__dirname, "..");

const srcDir = join(projectRoot, "node_modules", "onnxruntime-web", "dist");
const destDir = join(projectRoot, "public", "ort");

if (!existsSync(srcDir)) {
  console.error(`onnxruntime-web dist folder not found at ${srcDir}. Did "npm install" run?`);
  process.exit(1);
}

mkdirSync(destDir, { recursive: true });
cpSync(srcDir, destDir, {
  recursive: true,
  filter: (src) => src.endsWith(".wasm") || src.endsWith(".mjs") || !src.includes("."),
});

console.log(`Copied onnxruntime-web runtime files from ${srcDir} to ${destDir}`);
