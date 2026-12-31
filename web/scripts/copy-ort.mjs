import { cpSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const srcDir = join(root, 'node_modules', 'onnxruntime-web', 'dist');
const dstDir = join(root, 'public', 'ort');

if (!existsSync(srcDir)) {
  console.warn('[copy-ort] onnxruntime-web/dist not found; skipping WASM asset copy.');
  process.exit(0);
}

mkdirSync(dstDir, { recursive: true });
let copied = 0;
for (const entry of readdirSync(srcDir)) {
  if (entry.startsWith('ort-wasm') && (entry.endsWith('.wasm') || entry.endsWith('.mjs'))) {
    cpSync(join(srcDir, entry), join(dstDir, entry));
    copied += 1;
  }
}
console.log(`[copy-ort] Copied ${copied} ONNX Runtime Web assets to public/ort/`);
