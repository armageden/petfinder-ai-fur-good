# PawTwin AI — PetFinder.my AI Fur Good

> Contest entry for **PetFinder.my - AI Fur Good** (not an official PetFinder.my service).

Browser-native digital micro-funding, calibrated long-stay risk, Shelter Twin matching, and anti-scam defense for PetFinder.my, animal shelters, and individual rescuers.

- **Live demo:** https://armageden.github.io/petfinder-ai-fur-good/
- **Embeddable widget mode:** https://armageden.github.io/petfinder-ai-fur-good/?embed=widget
- **Competition:** PetFinder.my - AI Fur Good (Kaggle Research Hackathon)
- **Licenses:** MIT for software code (`LICENSE`), CC BY 4.0 for written documentation (`DOCS-LICENSE.md`)

## Honest Provenance & Compliance

- Zero scraping, crawling, or automated requests against live PetFinder.my endpoints.
- Purely digital simulated checkout (DuitNow QR and Stripe Malaysia fee comparisons; zero real charges).
- Every exported artifact bundle carries an explicit `artifact_origin` (`smoke_test_synthetic` for local CI verification vs `kaggle_trained` after running the public Kaggle GPU notebook).

## Architecture

- **Model 1 — Adoption-Risk & AIPW Uplift** (`src/furfund_ml/adoption_model.py`): `RescuerID`-grouped `StratifiedGroupKFold`, Isotonic calibration (Brier + 10-bin ECE), leaky-CV audit, Doubly Robust AIPW uplift with cluster bootstrap CIs, exported as pure-JSON LightGBM trees.
- **Model 2 — Multi-Task Browser Vision ONNX** (`src/furfund_ml/vision_model.py`): `dHash`-grouped training, opset-17 static-graph ONNX export (Pawpularity, 12 composition traits, 128-d Shelter Twin embedding, non-pet OOD logit), plus quantized int8 Shelter Twin index.
- **Model 3 — Scam & Bot Shield** (`src/furfund_ml/fraud_model.py`): visual deduplication + behavioral velocity LightGBM guard operating at a 1% FPR ceiling, paired with browser `crypto.subtle` SHA-256 Proof-of-Work.
- **Zero-GPU Web App** (`web/src/App.tsx`): Vite + React + TypeScript + `onnxruntime-web` single-threaded WASM (`$0.00` inference cost; `$0.25 / 1k MAU` infra estimate vs `$72.00 / 1k MAU` LLM-API baseline).

## Quickstart & Verification

```bash
uv sync --python 3.12
uv run python scripts/build_notebook.py
uv run pytest -v
uv run python -m furfund_ml.pipeline --smoke --out-dir artifacts --epochs 1
uv run python scripts/sync_artifacts.py
cd web && npm ci && npm run copy-ort && npm test && npm run build
```

Docs validation: `python3 scripts/docs-check.py --sync-overviews --strict`

## Running on Real Competition Data (Kaggle GPU)

Upload `notebooks/petfinder_ai_fur_good_pipeline.ipynb` to Kaggle Notebooks (it embeds `src/furfund_ml/` and runs standalone with Internet disabled), attach the PetFinder.my AI Fur Good competition dataset, confirm `SMOKE_MODE = False`, and run all cells. Download the generated JSON/ONNX outputs into the local artifacts folder, re-run `uv run python scripts/sync_artifacts.py`, verify tests, and redeploy.
