# AGENTS.md — PetFinder.my AI Fur Good

Nearest source of truth for agents working in this repository.

## Project snapshot

- **Stack:** Python 3.12 (`uv`, LightGBM, PyTorch CPU, ONNX) + Vite/React/TypeScript (`onnxruntime-web`, Vitest).
- **Docs tier:** Small (promoted after adding `web/` and cross-language parity suite).
- **Setup:** `uv sync --python 3.12` · `cd web && npm ci && npm run copy-ort`
- **Verify:** `uv run pytest -v` · `uv run python scripts/sync_artifacts.py` · `cd web && npm test && npm run build` · `python3 scripts/docs-check.py --sync-overviews --strict`

## Knowledge base index

| Docs folder | Covers | Read when (skip otherwise) |
|---|---|---|
| [docs/00-how-to/](docs/00-how-to/00-overview.md) | Task recipes | **Running training, syncing artifacts, or deploying `web/`** |
| [docs/01-ml-pipeline/](docs/01-ml-pipeline/00-overview.md) | Models 1–3, splits, ONNX export | Changing Python ML, features, calibration, or AIPW uplift |
| [docs/02-web-app/](docs/02-web-app/00-overview.md) | Browser WASM/ONNX engine & 4 views | Editing `web/src/` inference, Twin Card, widget, or UI |
| [docs/03-submission/](docs/03-submission/00-overview.md) | Writeup draft & video storyboard | Updating Kaggle submission narrative or demo script |

## Working rules

1. **Read before writing.** Verify paths, symbols, flags, and commands in-session, or mark unverified claims `Unverified:`.
2. **Competition invariants.** Zero scraping of live PetFinder.my; purely digital simulated checkout; MIT code (`LICENSE`) & CC BY 4.0 docs (`DOCS-LICENSE.md`); honest `artifact_origin` provenance; never commit secrets.
3. **Respect git policy.** Never auto-commit or rewrite git history unless explicitly instructed.
4. **Mandatory docs sync.** After ANY code, config, or script change, follow `.claude/agents/docs-updater.md`, run `python3 scripts/docs-check.py --sync-overviews --strict --diff`, and end with:
   `Docs checked/updated: <comma-separated files> | none required (<reason>)`
