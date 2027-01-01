---
description: Browser-side ONNX Runtime Web WASM inference, pure-TS LightGBM parity, and 4 studio views.
universe: live
covers:
  - web/src/ml/types.ts
  - web/src/ml/lgbm.ts
  - web/src/ml/vision.ts
  - web/src/ml/twinCard.ts
  - web/src/App.tsx
  - web/src/components/ShelterTwinStudio.tsx
  - web/src/components/ListingWidgetSandbox.tsx
  - web/src/components/FraudShieldConsole.tsx
  - web/src/components/AuditAndEconomics.tsx
symbols:
  - LoadedArtifacts
  - extractAdoptionFeatures
  - extractAdoptionFeaturesForModel
  - parseEmbedPetParams
  - scoreTfidfText
  - predictAdoptionFromJson
  - predictFraudFromJson
  - warmVisionSession
  - runVisionInference
  - sanitizePetName
  - solveHashcashPoW
  - renderTwinImpactCard
  - renderRescuerPosterCard
  - LinkedVisionFeatures
  - ShelterTwinStudio
  - ListingWidgetSandbox
  - FraudShieldConsole
  - AuditAndEconomics
last_verified: 2026-12-31
---

# Browser Inference and UI Architecture

**Back:** [00-overview](./00-overview.md)

## Invariants

- **Single-thread WASM:** `ort.env.wasm.numThreads = 1` keeps ONNX Runtime Web functional on static hosts without COOP/COEP headers.
- **Zero server inference:** All scoring (vision CNN, dHash64 deduplication, LightGBM trees, isotonic calibration, SHA-256 PoW) executes locally in browser.
- **Honest UI badges:** `App` reads `artifact_origin` directly and displays a synthetic banner for `smoke_test_synthetic` artifacts.
- **Embed mode:** Query parameter `?embed=widget` mounts only `ListingWidgetSandbox` for PetFinder.my iframe previews; `parseEmbedPetParams` reads and clamps optional listing query params (`type`, `age`, `color`, `sterilized`, `vaccinated`, `dewormed`, `health`, `fee`, `photos`, `desc`, `name`) so each listing renders live without a backend, and the generated embed snippet updates dynamically.
- **Simulated payments only:** Checkout displays DuitNow QR vs Stripe MY splits without real charges or card inputs.
- **Schema & norm compatibility:** `extractAdoptionFeaturesForModel` supports both legacy 23-feature v1 and multimodal 38-feature v2 (with pure-TS TF-IDF scoring); `runVisionInference` switches between `minus_one_one` (v1) and `imagenet` (v2) based on manifest metadata.
- **Name sanitization:** `sanitizePetName` strips UTF-8-as-Latin-1 mojibake and emoji bytes from legacy PetFinder CSV names before rendering cards or Canvas PNGs.
- **Donor & Rescuer Studio modes:** `ShelterTwinStudio` offers Donor Mode (Shelter Twin cards with credited thumbnail fallback, background ONNX pre-warm via `warmVisionSession`, separated `loadMs` vs `inferenceMs` display, and side-by-side dual-portrait `renderTwinImpactCard`) plus Rescuer Mode (1–5 photo ONNX ranking, OOD flyer blocking, dynamic Sterilized/Vaccinated/Dewormed poster milestone selection mirroring Python logic, 1080×1080 `renderRescuerPosterCard` PNG export, and live `LinkedVisionFeatures` handoff to `ListingWidgetSandbox`).
- **3-tier economics & audit views:** `AuditAndEconomics` computes live break-even donors across Browser ONNX, Self-Hosted Cloud GPU (`$18/1k MAU`), and Multimodal LLM API tiers, plus Model 1 modality ablation/QWK and Model 2 Teacher->Student Pareto panels when v2 metadata is present. `FraudShieldConsole` renders slow-bot PoW evasion metrics when present.

## Change Impact

- **Hits:** Changes to `web/src/ml/lgbm.ts` or `web/src/ml/types.ts` require running `npm test` inside `web/` to confirm `1e-5` Python parity.
- **Does not hit:** Python training code unless artifact schemas change.
- **External consumers:** End users and Kaggle judges testing fresh uploads in browsers.

## See

- `web/src/ml/types.ts`
- `web/src/ml/lgbm.ts`
- `web/src/ml/vision.ts`
- `web/src/ml/twinCard.ts`
- `web/src/ml/__tests__/parity.test.ts`
- `web/src/App.tsx`
- `web/src/components/ShelterTwinStudio.tsx`
- `web/src/components/ListingWidgetSandbox.tsx`
- `web/src/components/FraudShieldConsole.tsx`
- `web/src/components/AuditAndEconomics.tsx`
