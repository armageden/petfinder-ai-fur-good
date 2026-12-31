---
description: Develop, test Python-TypeScript parity, build, and deploy the static Vite web app.
universe: live
covers:
  - web/scripts/copy-ort.mjs
  - scripts/docs-check.py
symbols:
  - COVERAGE_GLOBS
last_verified: 2026-12-31
---

# Develop and Deploy Web App

**Back:** [00-overview](./00-overview.md)

## Goal

Run the React + `onnxruntime-web` studio locally, verify Python-to-TypeScript numerical parity, and deploy via GitHub Pages.

## Steps

1. Run `uv run python scripts/sync_artifacts.py` so the web public artifacts folder and parity fixture match the exported model artifacts.
2. Install web dependencies inside `web/` with `npm ci` (or `npm install`) and run `npm run copy-ort` to copy WASM binaries.
3. Run Vitest parity checks: `npm test` inside `web/`.
4. Typecheck and build static assets: `npm run build` inside `web/`.
5. Preview locally with `npm run preview` inside `web/`, or push to `main` to run `.github/workflows/deploy-pages.yml`.

Use `?embed=widget` on the deployed URL to render only the compact PetFinder.my Care-Funding Bar.

## Change Impact

- **Hits:** `web/vite.config.ts`, `web/tsconfig.json`, and `.github/workflows/deploy-pages.yml`.
- **Does not hit:** `src/furfund_ml/` training logic.
- **External consumers:** Kaggle Writeup live demo link and iframe embed snippet.

## See

- `web/package.json`
- `web/vite.config.ts`
- `web/scripts/copy-ort.mjs`
- `scripts/docs-check.py`
- `.github/workflows/deploy-pages.yml`
