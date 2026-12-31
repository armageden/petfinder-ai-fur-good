"""Model 2: Multi-task client-side vision ONNX model and Shelter Twin retrieval index."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import time
from typing import Any
import numpy as np
import onnx
try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]
import pandas as pd
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from furfund_ml import SCHEMA_VERSION
from furfund_ml.adoption_model import extract_adoption_features, predict_adoption_from_json
from furfund_ml.data_discovery import PAWPULARITY_TRAITS, normalize_pawpularity_df
from furfund_ml.splits import compute_dhash64, make_phash_group_splits

IMAGE_SIZE = 224
_LAST_TRAINED_MODELS: dict[str, nn.Module] = {}


def preprocess_pil_image(img: Image.Image, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize RGB image to 224x224 and normalize to [-1, 1] NCHW float32."""
    resized = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - 0.5) * 2.0
    return np.transpose(arr, (2, 0, 1))


def _make_ood_tensor(rng: np.random.Generator, variant: int, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """Create deterministic non-pet OOD image tensors (noise, solids, checkerboards)."""
    if variant % 3 == 0:
        color = rng.uniform(-1.0, 1.0, size=(3, 1, 1)).astype(np.float32)
        return np.broadcast_to(color, (3, image_size, image_size)).copy()
    if variant % 3 == 1:
        return rng.uniform(-1.0, 1.0, size=(3, image_size, image_size)).astype(np.float32)
    grid = np.indices((image_size, image_size)).sum(axis=0) // 16
    pattern = ((grid % 2) * 2.0 - 1.0).astype(np.float32)
    c_scale = rng.uniform(0.3, 1.0, size=(3, 1, 1)).astype(np.float32)
    return np.broadcast_to(pattern, (3, image_size, image_size)) * c_scale


class _PawpularityTorchDataset(Dataset):
    def __init__(
        self,
        image_paths: list[Path],
        scores: np.ndarray,
        traits: np.ndarray,
        include_ood: bool = True,
        seed: int = 42,
    ) -> None:
        self.image_paths = image_paths
        self.scores = scores.astype(np.float32)
        self.traits = traits.astype(np.float32)
        self.include_ood = include_ood
        self.n_real = len(image_paths)
        self.n_ood = max(8, self.n_real // 3) if include_ood else 0
        self.seed = seed

    def __len__(self) -> int:
        return self.n_real + self.n_ood

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if idx < self.n_real:
            with Image.open(self.image_paths[idx]) as img:
                x = preprocess_pil_image(img)
            return (
                torch.from_numpy(x),
                torch.tensor([self.scores[idx] / 100.0], dtype=torch.float32),
                torch.from_numpy(self.traits[idx]),
                torch.tensor([1.0], dtype=torch.float32),
            )
        rng = np.random.default_rng(self.seed + idx * 97)
        x = _make_ood_tensor(rng, idx)
        return (
            torch.from_numpy(x),
            torch.tensor([0.5], dtype=torch.float32),
            torch.zeros(len(PAWPULARITY_TRAITS), dtype=torch.float32),
            torch.tensor([0.0], dtype=torch.float32),
        )


class _DepthwiseSepBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class FurFundVisionNet(nn.Module):
    """Lightweight multi-task CNN exporting Pawpularity, 12 traits, 128-d embedding, and pet OOD logit."""

    def __init__(self, num_traits: int = 12, emb_dim: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _DepthwiseSepBlock(24, 48, stride=2),
            _DepthwiseSepBlock(48, 96, stride=2),
            _DepthwiseSepBlock(96, 160, stride=2),
            _DepthwiseSepBlock(160, 256, stride=2),
            _DepthwiseSepBlock(256, 256, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_paw = nn.Linear(256, 1)
        self.head_traits = nn.Linear(256, num_traits)
        self.head_emb = nn.Linear(256, emb_dim)
        self.head_ood = nn.Linear(256, 1)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.pool(self.blocks(self.stem(x))).flatten(1)
        pawpularity = torch.sigmoid(self.head_paw(feat)) * 100.0
        traits_logits = self.head_traits(feat)
        embedding = F.normalize(self.head_emb(feat), p=2, dim=1)
        pet_ood_logit = self.head_ood(feat)
        return pawpularity, traits_logits, embedding, pet_ood_logit


def _build_backbone(backbone: str) -> tuple[nn.Module, str]:
    if backbone == "custom":
        return FurFundVisionNet(num_traits=len(PAWPULARITY_TRAITS), emb_dim=128), "custom"
    if backbone == "timm_mobilenetv3":
        try:
            import timm  # optional Kaggle GPU dependency

            class _TimmWrapper(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.enc = timm.create_model(
                        "mobilenetv3_small_100", pretrained=True, num_classes=0
                    )
                    # mobilenetv3_small_100 reports num_features=576 before conv_head,
                    # whereas forward(num_classes=0) outputs 1024-d pooled features.
                    was_training = self.enc.training
                    self.enc.eval()
                    with torch.no_grad():
                        dim = int(self.enc(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)).shape[1])
                    self.enc.train(was_training)
                    self.head_paw = nn.Linear(dim, 1)
                    self.head_traits = nn.Linear(dim, len(PAWPULARITY_TRAITS))
                    self.head_emb = nn.Linear(dim, 128)
                    self.head_ood = nn.Linear(dim, 1)

                def forward(
                    self, x: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                    feat = self.enc(x)
                    return (
                        torch.sigmoid(self.head_paw(feat)) * 100.0,
                        self.head_traits(feat),
                        F.normalize(self.head_emb(feat), p=2, dim=1),
                        self.head_ood(feat),
                    )

            return _TimmWrapper(), "timm_mobilenetv3_small_100"
        except Exception as exc:
            print(
                f"[vision_model] timm mobilenetv3_small_100 unavailable ({exc}); "
                "falling back to custom FurFundVisionNet."
            )
            return FurFundVisionNet(num_traits=len(PAWPULARITY_TRAITS), emb_dim=128), "custom_fallback"
    raise ValueError(f"Unsupported backbone: {backbone}")


def _export_onnx(model: nn.Module, onnx_path: Path) -> None:
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    export_kwargs: dict[str, Any] = {
        "input_names": ["image"],
        "output_names": ["pawpularity", "traits_logits", "embedding", "pet_ood_logit"],
        "dynamic_axes": {
            "image": {0: "batch"},
            "pawpularity": {0: "batch"},
            "traits_logits": {0: "batch"},
            "embedding": {0: "batch"},
            "pet_ood_logit": {0: "batch"},
        },
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)


def train_vision_model(
    pawpularity_csv: Path,
    pawpularity_images_dir: Path,
    onnx_path: Path,
    artifact_origin: str,
    epochs: int = 2,
    batch_size: int = 32,
    backbone: str = "custom",
    seed: int = 42,
) -> dict[str, Any]:
    """Train multi-task vision network on pHash-grouped splits and export verified ONNX."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    df = normalize_pawpularity_df(pd.read_csv(pawpularity_csv))
    image_map: dict[str, Path] = {}
    for item_id in df["Id"].astype(str):
        candidate = pawpularity_images_dir / f"{item_id}.jpg"
        if candidate.exists():
            image_map[item_id] = candidate
    df = df[df["Id"].astype(str).isin(image_map)].reset_index(drop=True)
    if len(df) < 10:
        raise ValueError("Need at least 10 valid Pawpularity images to train vision model.")

    folds, clusters, _hashes = make_phash_group_splits(df, image_map, n_splits=5, max_hamming=6)
    val_mask = folds == 0
    tr_mask = ~val_mask

    y_score = df["Pawpularity"].to_numpy(dtype=np.float32)
    y_traits = df[PAWPULARITY_TRAITS].to_numpy(dtype=np.float32)

    # Baselines on identical pHash-grouped split.
    mean_pred = np.full(int(val_mask.sum()), float(y_score[tr_mask].mean()), dtype=np.float32)
    baseline_mean_rmse = float(np.sqrt(mean_squared_error(y_score[val_mask], mean_pred)))

    ridge = Ridge(alpha=1.0).fit(y_traits[tr_mask], y_score[tr_mask])
    ridge_pred = np.clip(ridge.predict(y_traits[val_mask]), 1.0, 100.0)
    baseline_ridge_rmse = float(np.sqrt(mean_squared_error(y_score[val_mask], ridge_pred)))

    tr_paths = [image_map[str(i)] for i in df.loc[tr_mask, "Id"]]
    va_paths = [image_map[str(i)] for i in df.loc[val_mask, "Id"]]

    tr_ds = _PawpularityTorchDataset(tr_paths, y_score[tr_mask], y_traits[tr_mask], include_ood=True, seed=seed)
    va_ds = _PawpularityTorchDataset(va_paths, y_score[val_mask], y_traits[val_mask], include_ood=True, seed=seed + 5000)

    use_cuda = torch.cuda.is_available()
    effective_bs = 64 if (use_cuda and batch_size == 32) else batch_size
    loader_workers = 2 if use_cuda else 0
    tr_loader = DataLoader(
        tr_ds,
        batch_size=effective_bs,
        shuffle=True,
        num_workers=loader_workers,
        pin_memory=use_cuda,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=effective_bs,
        shuffle=False,
        num_workers=loader_workers,
        pin_memory=use_cuda,
    )

    device = torch.device("cuda" if use_cuda else "cpu")
    model, resolved_backbone = _build_backbone(backbone)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    total_epochs = max(1, epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs)

    for epoch in range(total_epochs):
        model.train()
        running_loss = 0.0
        steps = 0
        for xb, paw_b, trait_b, ood_b in tr_loader:
            xb = xb.to(device)
            paw_b = paw_b.to(device)
            trait_b = trait_b.to(device)
            ood_b = ood_b.to(device)

            pred_paw, pred_traits, _emb, pred_ood = model(xb)
            in_dist = ood_b.squeeze(1) > 0.5
            loss_ood = F.binary_cross_entropy_with_logits(pred_ood, ood_b)
            if in_dist.any():
                loss_paw = F.mse_loss(pred_paw[in_dist] / 100.0, paw_b[in_dist])
                loss_traits = F.binary_cross_entropy_with_logits(pred_traits[in_dist], trait_b[in_dist])
            else:
                loss_paw = torch.tensor(0.0, device=device)
                loss_traits = torch.tensor(0.0, device=device)
            loss = loss_paw + 0.5 * loss_traits + 0.4 * loss_ood

            opt.zero_grad()
            loss.backward()
            opt.step()
            running_loss += float(loss.item())
            steps += 1
        scheduler.step()
        print(
            f"[vision_model] Epoch {epoch + 1}/{total_epochs} | "
            f"train_loss={running_loss / max(1, steps):.4f} | device={device.type}"
        )

    model.eval()
    val_paw_preds, val_paw_true = [], []
    val_trait_preds, val_trait_true = [], []
    val_ood_preds, val_ood_true = [], []
    with torch.no_grad():
        for xb, paw_b, trait_b, ood_b in va_loader:
            pred_paw, pred_traits, _emb, pred_ood = model(xb.to(device))
            in_dist = ood_b.squeeze(1) > 0.5
            if in_dist.any():
                val_paw_preds.append(pred_paw[in_dist].cpu().numpy().ravel())
                val_paw_true.append((paw_b[in_dist].numpy().ravel() * 100.0))
                val_trait_preds.append(torch.sigmoid(pred_traits[in_dist]).cpu().numpy())
                val_trait_true.append(trait_b[in_dist].numpy())
            val_ood_preds.append(torch.sigmoid(pred_ood).cpu().numpy().ravel())
            val_ood_true.append(ood_b.numpy().ravel())

    paw_preds_arr = np.concatenate(val_paw_preds)
    paw_true_arr = np.concatenate(val_paw_true)
    cnn_rmse = float(np.sqrt(mean_squared_error(paw_true_arr, paw_preds_arr)))

    t_pred = np.vstack(val_trait_preds)
    t_true = np.vstack(val_trait_true)
    trait_aucs: list[float] = []
    for j in range(len(PAWPULARITY_TRAITS)):
        if len(np.unique(t_true[:, j])) >= 2:
            trait_aucs.append(float(roc_auc_score(t_true[:, j], t_pred[:, j])))
    macro_trait_auc = float(np.mean(trait_aucs)) if trait_aucs else 0.5

    ood_auc = float(roc_auc_score(np.concatenate(val_ood_true), np.concatenate(val_ood_preds)))

    _export_onnx(model, onnx_path)
    onnx_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    model_cpu = model.to("cpu").eval()
    _LAST_TRAINED_MODELS[str(onnx_path.resolve())] = model_cpu

    # Verify runtime execution & measure single-image CPU latency (ONNX Runtime or PyTorch fallback).
    probe = np.random.default_rng(seed).normal(0, 0.5, size=(1, 3, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
    t0 = time.perf_counter()
    if ort is not None:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        outs = sess.run(None, {"image": probe})
        runtime_backend = "onnxruntime"
    else:
        with torch.no_grad():
            outs = [t.numpy() for t in model_cpu(torch.from_numpy(probe))]
        runtime_backend = "pytorch_cpu_fallback"
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if len(outs) != 4:
        raise RuntimeError(f"Expected 4 ONNX outputs, got {len(outs)}")

    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_origin": artifact_origin,
        "backbone": resolved_backbone,
        "runtime_verifier": runtime_backend,
        "onnx_file": onnx_path.name,
        "onnx_size_mb": round(float(onnx_size_mb), 4),
        "cpu_single_image_latency_ms": round(float(latency_ms), 2),
        "n_images": int(len(df)),
        "n_phash_clusters": int(len(set(clusters.values()))),
        "cv_scheme": "StratifiedGroupKFold(n_splits=5, group=dHashCluster)",
        "val_metrics": {
            "mean_baseline_rmse": round(baseline_mean_rmse, 4),
            "ridge_on_oracle_traits_rmse": round(baseline_ridge_rmse, 4),
            "onnx_cnn_rmse": round(cnn_rmse, 4),
            "traits_macro_roc_auc": round(macro_trait_auc, 4),
            "pet_ood_roc_auc": round(ood_auc, 4),
        },
    }


def _recommended_milestone(row: pd.Series) -> tuple[str, int]:
    if int(row.get("Sterilized", 3)) != 1:
        return ("Sterilization Sponsorship", 60)
    if int(row.get("Vaccinated", 3)) != 1:
        return ("Vaccination Boost", 30)
    if int(row.get("Dewormed", 3)) != 1:
        return ("Deworming Care Pack", 15)
    return ("Nutrition & Vet Care Pack", 20)


def build_shelter_twin_index(
    adoption_csv: Path,
    adoption_model_dict: dict[str, Any],
    onnx_path: Path,
    out_path: Path,
    artifact_origin: str,
    adoption_images_dir: Path | None = None,
    fallback_images_dir: Path | None = None,
    max_items: int = 300,
) -> dict[str, Any]:
    """Build compact quantized int8 embedding index for in-browser Shelter Twin matching."""
    df = pd.read_csv(adoption_csv)
    X = extract_adoption_features(df)
    _raw, cal_risk = predict_adoption_from_json(adoption_model_dict, X)
    df = df.copy()
    df["long_stay_risk"] = cal_risk
    if "PhotoAmt" in df.columns:
        with_photos = df[pd.to_numeric(df["PhotoAmt"], errors="coerce").fillna(0) > 0]
        if len(with_photos) >= min(20, max_items):
            df = with_photos
    df = df.sort_values("long_stay_risk", ascending=False).head(max_items).reset_index(drop=True)

    fallback_pool: list[Path] = []
    if fallback_images_dir is not None and fallback_images_dir.exists():
        fallback_pool = sorted(fallback_images_dir.glob("*.jpg"))[:max_items]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]) if ort is not None else None
    torch_fallback = None if sess is not None else _LAST_TRAINED_MODELS.get(str(onnx_path.resolve()))
    records: list[dict[str, Any]] = []

    for idx, row in df.iterrows():
        pet_id = str(row.get("PetID", f"pet_{idx}"))
        img_path: Path | None = None
        if adoption_images_dir is not None and adoption_images_dir.exists():
            cand = adoption_images_dir / f"{pet_id}-1.jpg"
            if cand.exists():
                img_path = cand
        if img_path is None and fallback_pool:
            img_path = fallback_pool[idx % len(fallback_pool)]

        if img_path is not None and img_path.exists():
            with Image.open(img_path) as im:
                inp = preprocess_pil_image(im)[None, ...]
            if sess is not None:
                _paw, _tr, emb_out, _ood = sess.run(None, {"image": inp})
                emb = emb_out[0].astype(np.float32)
            elif torch_fallback is not None:
                with torch.no_grad():
                    _paw, _tr, emb_t, _ood = torch_fallback(torch.from_numpy(inp))
                emb = emb_t[0].numpy().astype(np.float32)
            else:
                raise RuntimeError("Neither onnxruntime nor cached PyTorch model available for twin index.")
            dhash_hex = f"{compute_dhash64(img_path):016x}"
        else:
            emb = np.zeros(128, dtype=np.float32)
            emb[0] = 1.0
            dhash_hex = "0" * 16

        max_abs = float(np.max(np.abs(emb)))
        scale = max_abs / 127.0 if max_abs > 1e-8 else 1.0 / 127.0
        emb_int8 = np.clip(np.round(emb / scale), -127, 127).astype(int).tolist()

        milestone_label, milestone_rm = _recommended_milestone(row)
        raw_name = str(row.get("Name", "") or "").strip()
        display_name = raw_name if raw_name and raw_name.lower() != "nan" else f"Rescue #{idx + 1}"

        records.append(
            {
                "pet_id": pet_id,
                "name": display_name[:32],
                "species": "Dog" if int(row.get("Type", 1)) == 1 else "Cat",
                "age_months": int(row.get("Age", 0)),
                "vaccinated": int(row.get("Vaccinated", 3)) == 1,
                "dewormed": int(row.get("Dewormed", 3)) == 1,
                "sterilized": int(row.get("Sterilized", 3)) == 1,
                "long_stay_risk": round(float(row["long_stay_risk"]), 4),
                "milestone_label": milestone_label,
                "milestone_rm": milestone_rm,
                "dhash64": dhash_hex,
                "emb_scale": round(scale, 8),
                "emb_int8": emb_int8,
            }
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_origin": artifact_origin,
        "embedding_dim": 128,
        "quantization": "symmetric_int8",
        "count": len(records),
        "pets": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload
