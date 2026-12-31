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
- **Exact 23-feature contract:** `extract_adoption_features` defines the feature order and regexes replicated by `web/src/ml/lgbm.ts`.
- **AIPW overlap guard:** Interventions with fewer than 5 treated or control samples return `null` uplift instead of dividing by zero.
- **Static ONNX export:** `FurFundVisionNet` (or optional `timm` `mobilenetv3_small_100` on GPU with forward-probed feature dimension and automatic offline fallback) exports opset-17 static graph with 4 outputs (`pawpularity`, `traits_logits`, `embedding`, `pet_ood_logit`) and `dynamo=False` when supported; runtime checks fall back to PyTorch CPU when `onnxruntime` is absent.
- **Recursive discovery & photo priority:** `discover_datasets` falls back to header-verified `rglob` scanning for nested Kaggle archives, and `build_shelter_twin_index` prefers rows with `PhotoAmt > 0`.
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
- `tests/test_splits.py`
- `tests/test_parity_and_pipeline.py`
