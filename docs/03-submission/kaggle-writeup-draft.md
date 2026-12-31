---
description: PawTwin AI Kaggle Writeup populated with verified v1 kaggle_trained metrics pending v2 Version 4 upgrade.
universe: live
covers:
  - README.md
  - notebooks/petfinder_ai_fur_good_pipeline.ipynb
symbols:
  - PawTwin AI
last_verified: 2026-12-31
---

# Kaggle Writeup Draft (1,500-Word Limit)

**Back:** [00-overview](./00-overview.md)

## Problem & Who Pays

Shelters and individual rescuers on PetFinder.my struggle with donor fatigue from static Donate Now buttons and cannot afford cloud GPU or LLM API bills. **PawTwin AI** (contest entry — not an official PetFinder.my service) converts everyday browsing and pet-owner moments into micro-sponsorships at near-zero operating cost:

- **Embeddable Listing Bar:** Placed on PetFinder.my adoption pages (demonstrated on a synthetic sandbox; zero live scraping), highlighting calibrated long-stay risk and concrete care milestones (RM 15 Deworming, RM 30 Vaccination, RM 60 Sterilization).
- **Rescue Twin Studio (Donor Mode):** Pet owners upload their own pet photo for free instant photo diagnostics and match to an overlooked shelter twin (`300` high-urgency pets indexed locally, credited thumbnails supported when present), then unlock a shareable side-by-side Twin Impact Card via simulated DuitNow QR micro-sponsorship (RM 15–60).
- **Multi-Photo Rescuer Campaign Optimizer (Rescuer Mode):** Rescuers upload 1–5 rescue photos to rank the highest-Pawpularity hero image in-browser, block non-pet flyers/OOD images, fuse live ONNX visual outputs directly into Model 1, and export a 1080×1080 adoption & micro-funding poster PNG.
- **Simulated Hooks:** Payment settlement (DuitNow QR 0% NGO vs Stripe MY 3% + RM 1) and pledge persistence are simulated client-side so judges can test fresh inputs safely without real charges.

## Data Science & Validation (30%)

All models trained end-to-end on real PetFinder.my competition data on Kaggle **GPU T4 x2** (`artifact_origin: kaggle_trained`, total browser bundle **`8.812 MB / 15.0 MB` budget**):

- **Model 1 — Adoption-Risk & AIPW Uplift (`14,993` profiles, `5,595` unique `RescuerID`s; top rescuer holds `459` listings):**
  - `StratifiedGroupKFold(n_splits=5, group=RescuerID)`: Dummy prior `ROC AUC 0.4695` (`Brier 0.2018`); Logistic `ROC AUC 0.7003` (`PR 0.4617`, `Brier 0.1817`, `ECE 0.0109`); LightGBM raw **`ROC AUC 0.7289`** (`PR 0.4956`, `Brier 0.1748`, `ECE 0.0136`); LightGBM + Isotonic calibration `ROC AUC 0.7237` (`Brier 0.1754`, **`ECE 0.0065`** — `2.1x` lower calibration error).
  - **Leakage audit:** Naive `StratifiedKFold` inflates AUC to `0.7556` (**`+0.0319` AUC leakage**).
  - **AIPW observational uplift (95% Rescuer-clustered CI):** Multi-Photo Upgrade (`RM 0`): **`+7.04 pp`** `[+4.9, +9.5]`; Deworming (`RM 15`): **`+4.88 pp`** `[+2.1, +8.0]` (`+3.25 pp` per RM 10); Rich Story (`RM 0`): `+3.79 pp` `[-0.2, +7.2]`; Vaccination (`RM 30`): `-2.48 pp` `[-5.3, +0.5]`; Sterilization (`RM 60`): `-11.76 pp` `[-14.7, -9.0]` (textbook reverse-causality confounding: shelters sterilize older/longer-waiting pets already in care, so we never present observational coefficients as RCT ROI).
- **Model 2 — Multi-Task Browser Vision ONNX (`9,912` photos, `9,883` `dHash` clusters; `29` near-duplicates collapsed):**
  - Fine-tuned `timm_mobilenetv3_small_100` (6 epochs CUDA, train loss `0.2172 -> 0.1711`), exported static opset-17 ONNX (**`6.3554 MB`**, `12.09 ms` CPU fallback latency).
  - Beats both baselines on `dHash`-grouped val split: Mean baseline RMSE `20.5526`, Ridge on oracle traits RMSE `20.5421`, **ONNX CNN RMSE `20.4792`**, **12-trait macro `ROC AUC 0.7087`**, synthetic OOD `ROC AUC 1.0`.
- **Model 3 — Scam & Bot Shield (5-fold CV, synthetic adversarial benchmark):**
  - Combined LightGBM: `ROC AUC 0.9999`, `PR AUC 0.9993`, `Recall @ 1% FPR 0.9952` (vs visual-dedup-only `0.5619`, behavioral-only `0.8810`; Logistic baseline `1.0000` confirming benchmark simplicity). Paired with browser `crypto.subtle` SHA-256 Proof-of-Work.

## Unit Economics & Margin (10%)

- **Browser-native inference:** `$0.00 / 1,000 MAU` (`onnxruntime-web` single-thread WASM).
- **Static hosting + KV reserve (3-tier dual cost):** `$0.25 / 1,000 MAU` (Browser ONNX + Static CDN) vs `$18.00 / 1,000 MAU` (Self-Hosted Cloud GPU) vs `$72.00 / 1,000 MAU` (typical multimodal LLM wrapper — `288x` higher cost). Interactive Audit UI computes live break-even donors per month for every tier.
- **Fundraising sensitivity (per 1,000 MAU):** Bear (`1.5%` x `$3`) = `$45` (`99.44%` net DuitNow NGO, `$40.10` Stripe MY); Base (`3.5%` x `$5`) = `$175` (`99.86%` DuitNow NGO, `$161.80` Stripe MY); Bull (`6.0%` x `$6`) = `$360` (`99.93%` DuitNow NGO, `$335.75` Stripe MY).

## Honest Limitations

- Sterilization's negative AIPW estimate reflects observational confounding (reverse causality / selection into shelter care), not a claim that sterilization slows adoption.
- Model 2's `1.0` OOD AUC reflects synthetic distractors; validation on real non-pet user uploads (food, screenshots, selfies) is needed before production rollout.
- Model 3 trains on near-separable synthetic adversarial data (`Logistic 1.0000`) and requires real shelter abuse telemetry before automated blocking.
- Real competition photos are not redistributed in the public web repo; the Shelter Twin index stores anonymized metadata, `dHash64`, and quantized int8 embeddings only.

## Change Impact

- **Hits:** Final Kaggle Writeup submission copy and verified `kaggle_trained` metrics.
- **Does not hit:** Runtime application code or CI scripts.
- **External consumers:** Kaggle hackathon judges and reviewers.

## See

- `README.md`
- `notebooks/petfinder_ai_fur_good_pipeline.ipynb`
- `src/furfund_ml/economics.py`
