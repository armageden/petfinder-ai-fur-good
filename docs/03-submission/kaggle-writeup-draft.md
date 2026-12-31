---
description: Draft Kaggle Writeup structured for the 100-point rubric with pending real-data slots.
universe: live
covers:
  - README.md
  - notebooks/petfinder_ai_fur_good_pipeline.ipynb
symbols:
  - FurFund AI
last_verified: 2026-12-31
---

# Kaggle Writeup Draft (1,500-Word Limit)

**Back:** [00-overview](./00-overview.md)

## Problem & Who Pays

Shelters and individual rescuers on PetFinder.my struggle with donor fatigue from static Donate Now buttons and cannot afford cloud GPU or LLM API bills. **FurFund AI** converts everyday browsing and pet-owner vanity moments into micro-sponsorships with near-zero operating cost:

- **Embeddable Listing Bar:** Placed on PetFinder.my adoption pages (demonstrated on a synthetic sandbox; zero live scraping), highlighting calibrated long-stay risk and concrete care milestones (RM 15 Deworming, RM 30 Vaccination, RM 60 Sterilization).
- **Rescue Twin Studio:** Pet owners upload their own pet photo for free instant photo diagnostics and match to an overlooked shelter twin, then unlock a shareable Twin Impact Card via simulated DuitNow QR micro-sponsorship (RM 15–60).
- **Simulated Hooks:** Payment settlement (DuitNow QR 0% NGO vs Stripe MY 3% + RM 1) and pledge persistence are simulated client-side so judges can test fresh inputs safely without charges.

## Data Science & Validation (30%)

All models train end-to-end in `notebooks/petfinder_ai_fur_good_pipeline.ipynb` with zero leakage:

- **Model 1 (Adoption-Risk + AIPW Uplift):** `StratifiedGroupKFold` grouped by `RescuerID` across `14,993` profiles (`5,595` unique rescuers; top rescuer holds `459` listings), comparing Dummy, Logistic, LightGBM, and Isotonic-calibrated LightGBM on ROC AUC, PR AUC, Brier, and 10-bin ECE. Includes naive leaky `StratifiedKFold` inflation audit and Rescuer-clustered AIPW observational uplift with explicit confounding warnings.
  - Real Kaggle metrics: `[PENDING_KAGGLE_GPU_RUN]`
- **Model 2 (Multi-Task Vision ONNX):** `dHash`-grouped `StratifiedGroupKFold` (Hamming `<= 6`) across `9,912` images (`9,883` unique clusters; `29` near-duplicates collapsed), auto-selecting `mobilenetv3_small_100` on Kaggle GPU (forward-probed head dimension + automatic `FurFundVisionNet` offline fallback), exporting opset-17 static-graph ONNX predicting Pawpularity, 12 composition traits, 128-d L2-normalized embedding, and non-pet OOD logit.
  - Real Kaggle metrics: `[PENDING_KAGGLE_GPU_RUN]`
- **Model 3 (Scam & Bot Shield):** 5-fold CV LightGBM combining visual deduplication (`dHash` + cosine) and behavioral velocity at a 1% FPR ceiling, paired with browser `crypto.subtle` SHA-256 Proof-of-Work.
  - Real Kaggle metrics: `[PENDING_KAGGLE_GPU_RUN]`

## Unit Economics & Margin (10%)

- **Browser-native inference:** `$0.00 / 1,000 MAU` (runs in visitor browser via `onnxruntime-web` single-thread WASM).
- **Static hosting + KV reserve:** `$0.25 / 1,000 MAU` vs `$72.00 / 1,000 MAU` typical multimodal LLM wrapper (`288x` lower cost).
- **Fundraising sensitivity (per 1,000 MAU):** Bear (`1.5%` x `$3`) = `$45` (`99.4%` net DuitNow NGO); Base (`3.5%` x `$5`) = `$175` (`99.9%`); Bull (`6.0%` x `$6`) = `$360` (`99.9%`).

## Honest Limitations

- Observational AIPW uplift cannot prove randomized causality; shelter capacity and baseline health remain confounders.
- Model 3 trains on documented adversarial synthetic logs pending real shelter abuse telemetry.
- Local CI smoke artifacts carry `smoke_test_synthetic` provenance and must be swapped for `kaggle_trained` weights via the Kaggle GPU notebook for final judging.

## Change Impact

- **Hits:** Final Kaggle Writeup submission copy and real-metric placeholders after Kaggle GPU execution.
- **Does not hit:** Runtime application code or CI scripts.
- **External consumers:** Kaggle hackathon judges and reviewers.

## See

- `README.md`
- `notebooks/petfinder_ai_fur_good_pipeline.ipynb`
- `src/furfund_ml/economics.py`
