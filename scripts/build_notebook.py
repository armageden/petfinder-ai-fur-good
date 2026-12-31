"""Generate the standalone reproducible public Kaggle Notebook (v2 Grandmaster Pipeline)."""

from __future__ import annotations

import json
from pathlib import Path
import nbformat as nbf


def _collect_package_sources(pkg_dir: Path) -> dict[str, str]:
    sources: dict[str, str] = {}
    for py_path in sorted(pkg_dir.glob("*.py")):
        sources[py_path.name] = py_path.read_text(encoding="utf-8")
    if not sources:
        raise FileNotFoundError(f"No Python modules found in {pkg_dir}")
    return sources


def build_notebook(out_path: Path) -> Path:
    """Create and validate standalone v2 `petfinder_ai_fur_good_pipeline.ipynb`."""
    repo_root = Path(__file__).resolve().parent.parent
    pkg_sources = _collect_package_sources(repo_root / "src" / "furfund_ml")
    embedded_json = json.dumps(pkg_sources, ensure_ascii=True)

    bootstrap_code = (
        "from pathlib import Path\n"
        "import json\n"
        "import sys\n\n"
        "# Embedded mirror of src/furfund_ml/ so this notebook runs standalone on Kaggle\n"
        "# even with Internet disabled and zero external repo clones.\n"
        f"_EMBEDDED_FURFUND_ML = json.loads({embedded_json!r})\n\n"
        "_src_candidates = [\n"
        "    Path.cwd() / 'src' / 'furfund_ml',\n"
        "    Path.cwd().parent / 'src' / 'furfund_ml',\n"
        "]\n"
        "_found_src = next((p.parent for p in _src_candidates if p.exists()), None)\n"
        "if _found_src is None:\n"
        "    _work_root = Path('/kaggle/working/furfund_src') if Path('/kaggle/working').exists() else Path('furfund_src')\n"
        "    _pkg_dir = _work_root / 'furfund_ml'\n"
        "    _pkg_dir.mkdir(parents=True, exist_ok=True)\n"
        "    for _fname, _code in _EMBEDDED_FURFUND_ML.items():\n"
        "        (_pkg_dir / _fname).write_text(_code, encoding='utf-8')\n"
        "    _found_src = _work_root\n"
        "    print(f'Bootstrapped {len(_EMBEDDED_FURFUND_ML)} embedded furfund_ml modules into {_pkg_dir}')\n"
        "else:\n"
        "    print(f'Using local repo package from {_found_src}')\n\n"
        "if str(_found_src) not in sys.path:\n"
        "    sys.path.insert(0, str(_found_src))\n"
    )

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}

    cells = [
        nbf.v4.new_markdown_cell(
            """# PawTwin AI — PetFinder.my AI Fur Good (v2 Multimodal Pipeline)

> Contest entry for **PetFinder.my - AI Fur Good** (not an official PetFinder.my service).

**v2 Upgrades Over Baseline:**
1. **Model 2 (Teacher -> Student Distillation, ImageNet Norm):** Trains a `convnext_tiny` Teacher (`~110 MB`) on `dHash`-grouped Pawpularity splits with augmentations and differential LRs, then distills soft targets into a compact **`mobilenetv3_small_100` ONNX Student (`~6.4 MB`)** for zero-GPU browser execution. Exports 24 credited `240x240` JPEG rescue thumbnails for the live Shelter Twin UI.
2. **Model 1 (Multimodal Fusion + QWK + Leakage Audit):** Combines 33 tabular/interaction features + exported 400-term L2-normalized TF-IDF risk + real Model 2 visual quality predictions across `RescuerID`-grouped `StratifiedGroupKFold`, reporting 4-stage modality ablation (including `train_sentiment/`), 5-class `AdoptionSpeed` QWK, Brier/ECE calibration, and Rescuer-clustered AIPW observational uplift.
3. **Model 3 (Real Hard-Negative Fraud + Evasion Stress Test):** Evaluates cropped/re-saved real PetFinder stolen-photo positives vs nearest-neighbor legitimate hard negatives plus a slow-bot evasion test comparing recall with vs without SHA-256 Proof-of-Work.
4. **Honest Provenance & Licensing:** MIT code (`LICENSE`), CC BY 4.0 docs (`DOCS-LICENSE.md`), zero live PetFinder.my scraping, standalone offline-ready."""
        ),
        nbf.v4.new_code_cell(bootstrap_code),
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from furfund_ml.data_discovery import discover_datasets
from furfund_ml.splits import compute_dhash64, cluster_near_duplicates
from furfund_ml.pipeline import run_pipeline

SMOKE_MODE = False  # Keep False on Kaggle; set True only for offline synthetic CI checks.
OUT_DIR = Path('/kaggle/working/artifacts') if Path('/kaggle/working').exists() else Path('artifacts')
BACKBONE = 'timm_mobilenetv3' if torch.cuda.is_available() else 'custom'
DISTILL_TEACHER = torch.cuda.is_available() and not SMOKE_MODE
EPOCHS = (8 if torch.cuda.is_available() else 2) if not SMOKE_MODE else 1
print(f'CUDA={torch.cuda.is_available()} | BACKBONE={BACKBONE} | DISTILL={DISTILL_TEACHER} | EPOCHS={EPOCHS} | SMOKE={SMOKE_MODE}')"""
        ),
        nbf.v4.new_markdown_cell(
            """## 1. Dataset Discovery & Leakage Audit

Auto-discover `/kaggle/input/competitions/petfinder-ai-fur-good/` (including `train_images/` and `train_sentiment/`) and quantify multi-listing rescuer overlap and near-duplicate photo clusters."""
        ),
        nbf.v4.new_code_cell(
            """ds = discover_datasets()
if not SMOKE_MODE and (ds.adoption_csv is None or ds.pawpularity_csv is None):
    raise FileNotFoundError(
        'Competition datasets not found under /kaggle/input. '
        'Attach `petfinder-ai-fur-good`.'
    )

print('Adoption images dir:', ds.adoption_images_dir)
print('Adoption sentiment dir:', ds.adoption_sentiment_dir)
if ds.adoption_csv is not None:
    adopt_df = pd.read_csv(ds.adoption_csv)
    print(f"Adoption rows: {len(adopt_df):,} | Unique RescuerIDs: {adopt_df['RescuerID'].nunique():,}")
    print('Top 5 RescuerID counts:', adopt_df['RescuerID'].value_counts().head(5).to_dict())
    print('AdoptionSpeed counts:\\n', adopt_df['AdoptionSpeed'].value_counts().sort_index())

if ds.pawpularity_csv is not None and ds.pawpularity_images_dir is not None:
    sample_imgs = sorted(ds.pawpularity_images_dir.glob('*.jpg'))
    print(f"Pawpularity images found: {len(sample_imgs):,}")"""
        ),
        nbf.v4.new_markdown_cell(
            """## 2. Run End-to-End v2 Training, Distillation, Multimodal Fusion & Export"""
        ),
        nbf.v4.new_code_cell(
            """manifest = run_pipeline(
    out_dir=OUT_DIR,
    smoke=SMOKE_MODE,
    epochs=EPOCHS,
    backbone=BACKBONE,
    distill_teacher=DISTILL_TEACHER,
)
print('Artifact origin:', manifest['artifact_origin'])
print(f"Pipeline v{manifest.get('pipeline_version', '2.0')} | Bundle: {manifest['browser_bundle_total_mb']:.3f} MB / {manifest['browser_bundle_budget_mb']:.1f} MB")
print(f"Twin thumbnails exported: {manifest.get('twin_thumbs_count', 0)} ({manifest.get('twin_thumbs_mb', 0):.3f} MB)")"""
        ),
        nbf.v4.new_markdown_cell(
            """## 3. Quantitative Evaluation: Modality Ablation, QWK, Pareto Table & Evasion Test"""
        ),
        nbf.v4.new_code_cell(
            """adoption_art = json.loads((OUT_DIR / 'adoption_risk_model.json').read_text())
print('=== Model 1: Adoption Risk CV (RescuerID-Grouped) ===')
print(pd.DataFrame({
    k: v for k, v in adoption_art['cv_metrics'].items() if isinstance(v, dict) and k != 'modality_ablation'
}).T)
print(f"Naive leaky StratifiedKFold AUC: {adoption_art['cv_metrics']['naive_leaky_stratified_auc']:.4f}")
print(f"Rescuer leakage inflation (AUC): {adoption_art['cv_metrics']['rescuer_leakage_inflation']:+.4f}")
print(f"5-class AdoptionSpeed QWK: {adoption_art['cv_metrics']['qwk_5class_adoption_speed']:.4f}")

print('\\n=== Model 1: 4-Stage Modality Ablation ===')
print(pd.DataFrame(adoption_art['cv_metrics']['modality_ablation']).T)

print('\\n=== AIPW Observational Uplift (Confounds Explicitly Noted) ===')
print(pd.DataFrame(adoption_art['aipw_uplift'])[['label', 'estimated_cost_rm', 'risk_reduction', 'ci95_low', 'ci95_high', 'risk_reduction_per_10_rm']])

print('\\n=== Model 2: Teacher -> Student Vision Pareto Summary ===')
print(json.dumps(manifest['summaries']['vision_val'], indent=2))

print('\\n=== Model 3: Anti-Fraud Hard-Negative CV + Ablations + Evasion ===')
print(json.dumps(manifest['summaries']['fraud_cv'], indent=2))

econ_art = json.loads((OUT_DIR / 'unit_economics.json').read_text())
print('\\n=== Unit Economics per 1,000 MAU ===')
print(pd.DataFrame(econ_art['scenarios_per_1k_mau']))"""
        ),
        nbf.v4.new_markdown_cell(
            """## 4. Diagnostic Plots & Model 1 Error Analysis"""
        ),
        nbf.v4.new_code_cell(
            """try:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    # (a) Modality ablation ROC AUC
    mod_ab = adoption_art['cv_metrics']['modality_ablation']
    m_labels = ['Tab\\nOnly', 'Tab+\\nTF-IDF', 'Tab+TFIDF\\n+Sent', 'Deployed\\n+Vision']
    m_vals = [
        mod_ab['tabular_only']['roc_auc'],
        mod_ab['tabular_plus_tfidf']['roc_auc'],
        mod_ab['tabular_plus_tfidf_plus_sentiment']['roc_auc'],
        mod_ab['deployed_multimodal_tabular_tfidf_vision']['roc_auc'],
    ]
    axes[0].bar(m_labels, m_vals, color=['#8AA39B', '#4C635B', '#0F766E', '#D98218'])
    axes[0].set_ylim(max(0.4, min(m_vals) - 0.05), min(1.0, max(m_vals) + 0.05))
    axes[0].set_title('Model 1 Modality Ablation (ROC AUC)')

    # (b) AIPW uplift with 95% cluster CIs
    up_rows = [u for u in adoption_art['aipw_uplift'] if u['risk_reduction'] is not None]
    if up_rows:
        labels = [u['label'][:20] for u in up_rows]
        vals = [u['risk_reduction'] * 100 for u in up_rows]
        err_lo = [vals[i] - up_rows[i]['ci95_low'] * 100 for i in range(len(up_rows))]
        err_hi = [up_rows[i]['ci95_high'] * 100 - vals[i] for i in range(len(up_rows))]
        axes[1].barh(labels, vals, xerr=[err_lo, err_hi], color='#0F766E', capsize=4)
        axes[1].axvline(0, color='gray', linewidth=1)
        axes[1].set_title('AIPW Risk Reduction (pp)')
        axes[1].set_xlabel('Wait-risk reduction (95% CI)')

    # (c) Fraud ablation + evasion stress test
    f_cv = manifest['summaries']['fraud_cv']
    grp_names = ['Visual\\nOnly', 'Behav\\nOnly', 'Combined\\nLGBM', 'Evade\\nNo PoW', 'Evade\\n+ PoW']
    recalls = [
        f_cv['ablation_visual_dedup_only']['recall_at_1pct_fpr'],
        f_cv['ablation_behavioral_only']['recall_at_1pct_fpr'],
        f_cv['lightgbm_combined']['recall_at_1pct_fpr'],
        f_cv['evasion_stress_test']['slow_bot_recall_without_pow'],
        f_cv['evasion_stress_test']['slow_bot_recall_with_pow'],
    ]
    axes[2].bar(grp_names, recalls, color=['#8AA39B', '#4C635B', '#112A22', '#C2362B', '#D98218'])
    axes[2].set_ylim(0, 1.08)
    axes[2].set_title('Model 3 Recall & Evasion Stress')

    plt.tight_layout()
    plt.show()
except ImportError:
    print('matplotlib not installed; skipping diagnostic plots.')"""
        ),
        nbf.v4.new_markdown_cell(
            """## 5. Artifact Parity & Drop-In Deployment Manifest"""
        ),
        nbf.v4.new_code_cell(
            """try:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT_DIR / 'pawpularity_multitask.onnx'), providers=['CPUExecutionProvider'])
    dummy_img = np.zeros((1, 3, 224, 224), dtype=np.float32)
    paw, traits, emb, ood = sess.run(None, {'image': dummy_img})
    print('ONNX shapes:', paw.shape, traits.shape, emb.shape, ood.shape)
    print('Embedding L2 norm:', float(np.linalg.norm(emb[0])))
except ImportError:
    print('onnxruntime not installed; ONNX graph verified via onnx.checker.check_model during export.')
print('Manifest SHA256s:', {k: v['sha256'][:12] for k, v in manifest['artifacts'].items()})"""
        ),
    ]

    nb["cells"] = cells
    nbf.validate(nb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        nbf.write(nb, fh)
    return out_path


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "notebooks" / "petfinder_ai_fur_good_pipeline.ipynb"
    written = build_notebook(target)
    print(f"Generated standalone v2 Kaggle notebook: {written} ({written.stat().st_size / 1024:.1f} KB)")
