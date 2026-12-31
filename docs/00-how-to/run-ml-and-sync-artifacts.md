---
description: Run smoke or Kaggle-backed ML training and sync SHA256-verified browser artifacts.
universe: live
covers:
  - scripts/build_notebook.py
  - scripts/sync_artifacts.py
  - src/furfund_ml/pipeline.py
symbols:
  - build_notebook
  - sync_artifacts
  - run_pipeline
last_verified: 2026-12-31
---

# Run ML Pipeline and Sync Artifacts

**Back:** [00-overview](./00-overview.md)

## Goal

Generate the reproducible Kaggle GPU notebook, run local synthetic verification or Kaggle-data training, and copy SHA256-verified browser artifacts plus the TypeScript parity fixture into `web/`.

## Steps

1. Sync Python 3.12 dependencies with `uv sync --python 3.12`.
2. Regenerate the Kaggle notebook with `uv run python scripts/build_notebook.py` (every code cell is `ast.parse`-verified by `uv run pytest -v`).
3. Run the local smoke pipeline: `uv run python -m furfund_ml.pipeline --smoke --out-dir artifacts --epochs 1` (v2 runs Vision -> visual feature extraction -> Multimodal Adoption -> Twin Index + thumbnails -> Fraud -> Economics).
4. Verify SHA256s, sync twin thumbnails and held-out demo samples (when present, otherwise synthesizing deterministic sample images), match duplicate scam sample to a catalog thumbnail, and emit the exact-width Vitest parity fixture (23-feat v1 or 38-feat v2): `uv run python scripts/sync_artifacts.py`.
5. Run Python tests: `uv run pytest -v`.

To replace smoke outputs with real competition weights, run `notebooks/petfinder_ai_fur_good_pipeline.ipynb` on Kaggle GPU (either via Kaggle CLI using `notebooks/kernel-metadata.json` or importing into Kaggle with `SMOKE_MODE = False`; auto-uses `timm_mobilenetv3` small backbone when online with automatic `FurFundVisionNet` fallback if offline), copy the downloaded outputs into the local artifacts folder, and re-run step 4.

## Change Impact

- **Hits:** `web/src/ml/__tests__/python_parity_fixture.json`, `web/public/samples/*.jpg`, and browser artifact bundle size checks (`< 15 MB`).
- **Does not hit:** `scripts/docs-check.py` config unless new modules are added.
- **External consumers:** `.github/workflows/deploy-pages.yml` checks for synced artifacts during static builds.

## See

- `src/furfund_ml/pipeline.py`
- `scripts/build_notebook.py`
- `scripts/sync_artifacts.py`
- `notebooks/petfinder_ai_fur_good_pipeline.ipynb`
