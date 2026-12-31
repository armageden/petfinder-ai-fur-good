---
description: Leak-free splits, Models 1-3, ONNX export, and pure-JSON evaluator invariants.
universe: live
covers:
  - src/furfund_ml/__init__.py
  - src/furfund_ml/data_discovery.py
  - src/furfund_ml/splits.py
  - src/furfund_ml/adoption_model.py
  - src/furfund_ml/vision_model.py
  - src/furfund_ml/fraud_model.py
  - src/furfund_ml/economics.py
symbols:
  - SCHEMA_VERSION
  - normalize_pawpularity_df
  - make_rescuer_group_splits
  - make_phash_group_splits
  - extract_adoption_features
  - predict_adoption_from_json
  - FurFundVisionNet
  - build_shelter_twin_index
  - predict_fraud_from_json
  - compute_unit_economics
last_verified: 2026-12-31
---

# Models, Splits, and Artifact Contracts

**Back:** [00-overview](./00-overview.md)

## Invariants

- **Honest provenance:** `--smoke` runs emit `"artifact_origin": "smoke_test_synthetic"`; real dataset runs emit `"kaggle_trained"`.
- **Leakage prevention:** Adoption splits group strictly by `RescuerID`; Pawpularity splits cluster near-duplicate images via 64-bit `dHash` before splitting.
- **Exact v2 38-feature contract:** `extract_adoption_features` defines the 33 tabular/text features + exported 400-term L2-normalized TF-IDF risk + 4 Model 2 visual quality predictions replicated by `web/src/ml/lgbm.ts` (which also stays backward-compatible with v1 23-feature artifacts).
- **Modality ablation & QWK:** `train_adoption_model` reports 4-stage `RescuerID`-grouped ablation (including sentiment JSON files when available) plus 5-class `AdoptionSpeed` QWK.
- **AIPW overlap guard:** Interventions with fewer than 5 treated or control samples return `null` uplift instead of dividing by zero.
- **Teacher -> Student ONNX export:** `train_vision_model` applies ImageNet normalization, augmentations, differential LRs, and optional `convnext_tiny` Teacher distillation into `mobilenetv3_small_100` (or `FurFundVisionNet` offline fallback), exporting opset-17 static graph with 4 outputs (`pawpularity`, `traits_logits`, `embedding`, `pet_ood_logit`) and `dynamo=False` when supported.
- **Real hard-negative fraud, thumbnails & held-out demo samples:** `build_shelter_twin_index` exports up to 24 credited `240x240` JPEG thumbnails (twin_thumbs directory) plus 1 held-out Dog and 1 held-out Cat `320x320` JPEG (demo_samples directory) for non-duplicate live testing, and `train_fraud_model` builds cropped/re-saved stolen-photo positives vs nearest-neighbor legitimate negatives plus a slow-bot evasion stress test.
- **Recursive discovery, photo priority & Kaggle metadata:** `discover_datasets` locates sentiment JSON folders and falls back to header-verified `rglob` scanning for nested Kaggle archives; `build_shelter_twin_index` prefers rows with `PhotoAmt > 0`; `notebooks/kernel-metadata.json` configures GPU T4 pushes via Kaggle CLI.
- **Payload budget:** Combined browser artifacts stay under `15.0 MB` and are SHA256-indexed in the manifest.

## Change Impact

- **Hits:** Changing feature order, regexes, or tree serialization breaks `web/src/ml/lgbm.ts` parity tests until `scripts/sync_artifacts.py` and `web/src/ml/lgbm.ts` are updated together.
- **Does not hit:** UI layout or `web/scripts/copy-ort.mjs`.
- **External consumers:** Public Kaggle Notebook and browser runtime loader.

## See

- `src/furfund_ml/__init__.py`
- `src/furfund_ml/data_discovery.py`
- `src/furfund_ml/splits.py`
- `src/furfund_ml/adoption_model.py`
- `src/furfund_ml/vision_model.py`
- `src/furfund_ml/fraud_model.py`
- `src/furfund_ml/economics.py`
- `notebooks/kernel-metadata.json`
- `tests/test_splits.py`
- `tests/test_parity_and_pipeline.py`
