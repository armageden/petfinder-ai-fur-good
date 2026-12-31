"""Model 2 v2: Teacher-distilled ImageNet-normalized vision ONNX + visual features + twin thumbs."""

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
from PIL import Image, ImageDraw, ImageEnhance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from furfund_ml import SCHEMA_VERSION
from furfund_ml.data_discovery import PAWPULARITY_TRAITS, normalize_pawpularity_df
from furfund_ml.splits import compute_dhash64, make_phash_group_splits

IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
VISUAL_DEFAULT_PAWPULARITY = 38.0
VISUAL_DEFAULT_BLUR = 0.05
VISUAL_DEFAULT_EYES = 0.75
VISUAL_DEFAULT_FACE = 0.85

_LAST_TRAINED_MODELS: dict[str, nn.Module] = {}


def preprocess_pil_image(img: Image.Image, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize RGB image to 224x224 and apply ImageNet normalization (NCHW float32)."""
    resized = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def _augment_pil(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    out = img.convert("RGB")
    if rng.random() < 0.5:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w, h = out.size
    if w >= 32 and h >= 32 and rng.random() < 0.8:
        scale = float(rng.uniform(0.84, 1.0))
        cw, ch = max(16, int(w * scale)), max(16, int(h * scale))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        out = out.crop((x0, y0, x0 + cw, y0 + ch))
    if rng.random() < 0.6:
        out = ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.88, 1.12)))
    if rng.random() < 0.6:
        out = ImageEnhance.Contrast(out).enhance(float(rng.uniform(0.88, 1.12)))
    return out


def _make_ood_tensor(rng: np.random.Generator, variant: int, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """Create 6 realistic non-pet OOD categories normalized with ImageNet mean/std."""
    kind = variant % 6
    if kind == 0:
        color = rng.uniform(0.0, 1.0, size=(3, 1, 1)).astype(np.float32)
        arr = np.broadcast_to(color, (3, image_size, image_size)).copy()
    elif kind == 1:
        arr = np.clip(rng.normal(0.5, 0.25, size=(3, image_size, image_size)), 0.0, 1.0).astype(np.float32)
    elif kind == 2:
        tile = int(rng.choice([16, 24, 32]))
        grid = np.indices((image_size, image_size)).sum(axis=0) // tile
        pat = (grid % 2).astype(np.float32)
        lo = float(rng.uniform(0.0, 0.15))
        hi = float(rng.uniform(0.85, 1.0))
        pat = lo + pat * (hi - lo)
        arr = np.broadcast_to(pat[None, ...], (3, image_size, image_size)).copy()
    elif kind == 3:
        # Synthetic document / screenshot card with horizontal text bars
        img = Image.new("RGB", (image_size, image_size), (246, 246, 244))
        d = ImageDraw.Draw(img)
        d.rectangle((16, 18, image_size - 16, 42), fill=(35, 45, 55))
        for row in range(62, image_size - 24, 18):
            end_x = int(rng.integers(90, image_size - 22))
            d.rectangle((22, row, end_x, row + 8), fill=(110, 118, 126))
        arr = np.transpose(np.asarray(img, dtype=np.float32) / 255.0, (2, 0, 1))
    elif kind == 4:
        # Synthetic UI / bar chart graphic
        img = Image.new("RGB", (image_size, image_size), (248, 250, 252))
        d = ImageDraw.Draw(img)
        palette = [(15, 118, 110), (217, 130, 24), (30, 64, 175), (194, 54, 43)]
        for i in range(6):
            bx = 22 + i * 32
            bh = int(rng.integers(36, 156))
            d.rectangle((bx, image_size - 28 - bh, bx + 20, image_size - 28), fill=palette[i % len(palette)])
        arr = np.transpose(np.asarray(img, dtype=np.float32) / 255.0, (2, 0, 1))
    else:
        # Smooth linear RGB gradient
        g = np.linspace(0.0, 1.0, image_size, dtype=np.float32)
        gx, gy = np.meshgrid(g, g)
        w = float(rng.uniform(0.0, 1.0))
        mix = w * gx + (1.0 - w) * gy
        c1 = rng.uniform(0.0, 1.0, size=(3, 1, 1)).astype(np.float32)
        c2 = rng.uniform(0.0, 1.0, size=(3, 1, 1)).astype(np.float32)
        arr = c1 * (1.0 - mix[None, ...]) + c2 * mix[None, ...]
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


class _PawpularityTorchDataset(Dataset):
    def __init__(
        self,
        image_paths: list[Path],
        scores: np.ndarray,
        traits: np.ndarray,
        include_ood: bool = True,
        augment: bool = False,
        soft_paw: np.ndarray | None = None,
        soft_traits: np.ndarray | None = None,
        seed: int = 42,
    ) -> None:
        self.image_paths = image_paths
        self.scores = scores.astype(np.float32)
        self.traits = traits.astype(np.float32)
        self.include_ood = include_ood
        self.augment = augment
        self.soft_paw = soft_paw.astype(np.float32) if soft_paw is not None else None
        self.soft_traits = soft_traits.astype(np.float32) if soft_traits is not None else None
        self.n_real = len(image_paths)
        self.n_ood = max(8, self.n_real // 4) if include_ood else 0
        self.seed = seed

    def __len__(self) -> int:
        return self.n_real + self.n_ood

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if idx < self.n_real:
            with Image.open(self.image_paths[idx]) as img:
                if self.augment:
                    rng = np.random.default_rng()
                    img = _augment_pil(img, rng)
                x = preprocess_pil_image(img)
            sp = float(self.soft_paw[idx]) if self.soft_paw is not None else float(self.scores[idx] / 100.0)
            st = (
                self.soft_traits[idx]
                if self.soft_traits is not None
                else self.traits[idx]
            )
            has_soft = 1.0 if self.soft_paw is not None else 0.0
            return (
                torch.from_numpy(x),
                torch.tensor([self.scores[idx] / 100.0], dtype=torch.float32),
                torch.from_numpy(self.traits[idx]),
                torch.tensor([1.0], dtype=torch.float32),
                torch.tensor([sp], dtype=torch.float32),
                torch.from_numpy(st.astype(np.float32)),
                torch.tensor([has_soft], dtype=torch.float32),
            )
        rng = np.random.default_rng(self.seed + idx * 97)
        x = _make_ood_tensor(rng, idx)
        z_t = torch.zeros(len(PAWPULARITY_TRAITS), dtype=torch.float32)
        return (
            torch.from_numpy(x),
            torch.tensor([0.5], dtype=torch.float32),
            z_t,
            torch.tensor([0.0], dtype=torch.float32),
            torch.tensor([0.5], dtype=torch.float32),
            z_t.clone(),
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

    def forward_with_logits(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.pool(self.blocks(self.stem(x))).flatten(1)
        return (
            self.head_paw(feat),
            self.head_traits(feat),
            F.normalize(self.head_emb(feat), p=2, dim=1),
            self.head_ood(feat),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        paw_logit, traits_logits, emb, ood_logit = self.forward_with_logits(x)
        return torch.sigmoid(paw_logit) * 100.0, traits_logits, emb, ood_logit


class _TimmMultiTaskNet(nn.Module):
    def __init__(self, model_name: str, num_traits: int = 12, emb_dim: int = 128) -> None:
        super().__init__()
        import timm

        self.enc = timm.create_model(model_name, pretrained=True, num_classes=0)
        was_training = self.enc.training
        self.enc.eval()
        with torch.no_grad():
            dim = int(self.enc(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)).shape[1])
        self.enc.train(was_training)
        self.head_paw = nn.Linear(dim, 1)
        self.head_traits = nn.Linear(dim, num_traits)
        self.head_emb = nn.Linear(dim, emb_dim)
        self.head_ood = nn.Linear(dim, 1)

    def forward_with_logits(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.enc(x)
        return (
            self.head_paw(feat),
            self.head_traits(feat),
            F.normalize(self.head_emb(feat), p=2, dim=1),
            self.head_ood(feat),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        paw_logit, traits_logits, emb, ood_logit = self.forward_with_logits(x)
        return torch.sigmoid(paw_logit) * 100.0, traits_logits, emb, ood_logit


def _build_backbone(backbone: str) -> tuple[nn.Module, str, bool]:
    if backbone == "custom":
        return FurFundVisionNet(num_traits=len(PAWPULARITY_TRAITS), emb_dim=128), "custom", False
    if backbone == "timm_mobilenetv3":
        try:
            model = _TimmMultiTaskNet("mobilenetv3_small_100", len(PAWPULARITY_TRAITS), 128)
            return model, "timm_mobilenetv3_small_100", True
        except Exception as exc:
            print(
                f"[vision_model] timm mobilenetv3_small_100 unavailable ({exc}); "
                "falling back to custom FurFundVisionNet."
            )
            return FurFundVisionNet(num_traits=len(PAWPULARITY_TRAITS), emb_dim=128), "custom_fallback", False
    raise ValueError(f"Unsupported backbone: {backbone}")


def _build_optimizer(model: nn.Module, is_pretrained: bool) -> torch.optim.Optimizer:
    if is_pretrained and hasattr(model, "enc"):
        enc_params = list(model.enc.parameters())
        enc_ids = {id(p) for p in enc_params}
        head_params = [p for p in model.parameters() if id(p) not in enc_ids]
        return torch.optim.AdamW(
            [
                {"params": enc_params, "lr": 1.5e-4, "weight_decay": 1e-2},
                {"params": head_params, "lr": 1.5e-3, "weight_decay": 1e-2},
            ]
        )
    return torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)


def _train_and_eval_loop(
    model: nn.Module,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    device: torch.device,
    epochs: int,
    is_pretrained: bool,
    tag: str,
) -> dict[str, float]:
    opt = _build_optimizer(model, is_pretrained)
    total_epochs = max(1, epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs)

    for epoch in range(total_epochs):
        model.train()
        running_loss = 0.0
        steps = 0
        for xb, paw_b, trait_b, ood_b, sp_b, st_b, has_soft_b in tr_loader:
            xb = xb.to(device)
            paw_b = paw_b.to(device)
            trait_b = trait_b.to(device)
            ood_b = ood_b.to(device)
            sp_b = sp_b.to(device)
            st_b = st_b.to(device)
            has_soft = (has_soft_b.to(device).squeeze(1) > 0.5)

            paw_logit, trait_logits, _emb, ood_logit = model.forward_with_logits(xb)
            in_dist = ood_b.squeeze(1) > 0.5
            loss_ood = F.binary_cross_entropy_with_logits(ood_logit, ood_b)

            if in_dist.any():
                hard_paw = F.binary_cross_entropy_with_logits(paw_logit[in_dist], paw_b[in_dist])
                hard_traits = F.binary_cross_entropy_with_logits(trait_logits[in_dist], trait_b[in_dist])
                hard_loss = 3.0 * hard_paw + 0.35 * hard_traits

                soft_mask = in_dist & has_soft
                if soft_mask.any():
                    d_paw = F.binary_cross_entropy_with_logits(paw_logit[soft_mask], sp_b[soft_mask])
                    d_traits = F.binary_cross_entropy_with_logits(trait_logits[soft_mask], st_b[soft_mask])
                    distill_loss = 3.0 * d_paw + 0.35 * d_traits
                    task_loss = 0.5 * hard_loss + 0.5 * distill_loss
                else:
                    task_loss = hard_loss
            else:
                task_loss = torch.tensor(0.0, device=device)

            loss = task_loss + 0.25 * loss_ood
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        print(
            f"[vision_model:{tag}] Epoch {epoch + 1}/{total_epochs} | "
            f"train_loss={running_loss / max(1, steps):.4f} | device={device.type}"
        )

    model.eval()
    val_paw_preds, val_paw_true = [], []
    val_trait_preds, val_trait_true = [], []
    val_ood_preds, val_ood_true = [], []
    with torch.no_grad():
        for xb, paw_b, trait_b, ood_b, *_rest in va_loader:
            pred_paw, pred_traits, _emb, pred_ood = model(xb.to(device))
            in_dist = ood_b.squeeze(1) > 0.5
            if in_dist.any():
                val_paw_preds.append(pred_paw[in_dist].cpu().numpy().ravel())
                val_paw_true.append(paw_b[in_dist].numpy().ravel() * 100.0)
                val_trait_preds.append(torch.sigmoid(pred_traits[in_dist]).cpu().numpy())
                val_trait_true.append(trait_b[in_dist].numpy())
            val_ood_preds.append(torch.sigmoid(pred_ood).cpu().numpy().ravel())
            val_ood_true.append(ood_b.numpy().ravel())

    cnn_rmse = float(np.sqrt(mean_squared_error(np.concatenate(val_paw_true), np.concatenate(val_paw_preds))))
    t_pred = np.vstack(val_trait_preds)
    t_true = np.vstack(val_trait_true)
    trait_aucs = [
        float(roc_auc_score(t_true[:, j], t_pred[:, j]))
        for j in range(len(PAWPULARITY_TRAITS))
        if len(np.unique(t_true[:, j])) >= 2
    ]
    macro_trait_auc = float(np.mean(trait_aucs)) if trait_aucs else 0.5
    ood_auc = float(roc_auc_score(np.concatenate(val_ood_true), np.concatenate(val_ood_preds)))
    return {
        "rmse": round(cnn_rmse, 4),
        "traits_macro_roc_auc": round(macro_trait_auc, 4),
        "pet_ood_roc_auc": round(ood_auc, 4),
    }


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
    distill_teacher: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Teacher->Student multi-task vision network on pHash-grouped splits and export ONNX."""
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

    mean_pred = np.full(int(val_mask.sum()), float(y_score[tr_mask].mean()), dtype=np.float32)
    baseline_mean_rmse = float(np.sqrt(mean_squared_error(y_score[val_mask], mean_pred)))

    ridge = Ridge(alpha=1.0).fit(y_traits[tr_mask], y_score[tr_mask])
    ridge_pred = np.clip(ridge.predict(y_traits[val_mask]), 1.0, 100.0)
    baseline_ridge_rmse = float(np.sqrt(mean_squared_error(y_score[val_mask], ridge_pred)))

    tr_paths = [image_map[str(i)] for i in df.loc[tr_mask, "Id"]]
    va_paths = [image_map[str(i)] for i in df.loc[val_mask, "Id"]]

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    effective_bs = 64 if (use_cuda and batch_size == 32) else batch_size
    loader_workers = 2 if use_cuda else 0

    va_ds = _PawpularityTorchDataset(
        va_paths, y_score[val_mask], y_traits[val_mask], include_ood=True, augment=False, seed=seed + 5000
    )
    va_loader = DataLoader(va_ds, batch_size=effective_bs, shuffle=False, num_workers=loader_workers, pin_memory=use_cuda)

    # Optional ConvNeXt-Tiny Teacher -> Student Knowledge Distillation on GPU.
    soft_paw: np.ndarray | None = None
    soft_traits: np.ndarray | None = None
    teacher_info: dict[str, Any] | None = None

    if distill_teacher and use_cuda:
        teacher = None
        teacher_name = ""
        for cand_name in ("convnext_tiny.fb_in22k_ft_in1k", "convnext_tiny"):
            try:
                teacher = _TimmMultiTaskNet(cand_name, len(PAWPULARITY_TRAITS), 128).to(device)
                teacher_name = cand_name
                break
            except Exception as exc:
                print(f"[vision_model] Teacher {cand_name} unavailable: {exc}")
        if teacher is not None:
            t_tr_ds = _PawpularityTorchDataset(
                tr_paths, y_score[tr_mask], y_traits[tr_mask], include_ood=True, augment=True, seed=seed
            )
            t_tr_loader = DataLoader(
                t_tr_ds, batch_size=32, shuffle=True, num_workers=loader_workers, pin_memory=True
            )
            t_metrics = _train_and_eval_loop(
                teacher, t_tr_loader, va_loader, device, epochs=5, is_pretrained=True, tag="teacher_convnext"
            )
            teacher_params = sum(p.numel() for p in teacher.parameters())
            teacher_mb = sum(p.numel() * p.element_size() for p in teacher.parameters()) / (1024 * 1024)
            teacher_info = {
                "name": teacher_name,
                "params_m": round(teacher_params / 1e6, 2),
                "approx_fp32_size_mb": round(teacher_mb, 2),
                "val_rmse": t_metrics["rmse"],
                "val_traits_macro_roc_auc": t_metrics["traits_macro_roc_auc"],
            }
            # Extract soft targets on clean train images (no OOD/aug).
            clean_tr_ds = _PawpularityTorchDataset(
                tr_paths, y_score[tr_mask], y_traits[tr_mask], include_ood=False, augment=False, seed=seed
            )
            clean_loader = DataLoader(clean_tr_ds, batch_size=64, shuffle=False, num_workers=loader_workers, pin_memory=True)
            sp_list, st_list = [], []
            teacher.eval()
            with torch.no_grad():
                for xb, *_rest in clean_loader:
                    p_out, tr_logits, _e, _o = teacher(xb.to(device))
                    sp_list.append(np.clip(p_out.cpu().numpy().ravel() / 100.0, 0.01, 0.99))
                    st_list.append(torch.sigmoid(tr_logits).cpu().numpy())
            soft_paw = np.concatenate(sp_list)
            soft_traits = np.vstack(st_list)
            del teacher
            torch.cuda.empty_cache()

    tr_ds = _PawpularityTorchDataset(
        tr_paths,
        y_score[tr_mask],
        y_traits[tr_mask],
        include_ood=True,
        augment=True,
        soft_paw=soft_paw,
        soft_traits=soft_traits,
        seed=seed,
    )
    tr_loader = DataLoader(
        tr_ds, batch_size=effective_bs, shuffle=True, num_workers=loader_workers, pin_memory=use_cuda
    )

    model, resolved_backbone, is_pretrained = _build_backbone(backbone)
    model = model.to(device)
    s_metrics = _train_and_eval_loop(
        model, tr_loader, va_loader, device, epochs=epochs, is_pretrained=is_pretrained, tag="student"
    )

    _export_onnx(model, onnx_path)
    onnx_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    model_cpu = model.to("cpu").eval()
    _LAST_TRAINED_MODELS[str(onnx_path.resolve())] = model_cpu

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

    val_metrics: dict[str, Any] = {
        "mean_baseline_rmse": round(baseline_mean_rmse, 4),
        "ridge_on_oracle_traits_rmse": round(baseline_ridge_rmse, 4),
        "onnx_cnn_rmse": s_metrics["rmse"],
        "traits_macro_roc_auc": s_metrics["traits_macro_roc_auc"],
        "pet_ood_roc_auc": s_metrics["pet_ood_roc_auc"],
    }
    if teacher_info is not None:
        val_metrics["teacher_convnext_rmse"] = teacher_info["val_rmse"]
        val_metrics["teacher_convnext_traits_auc"] = teacher_info["val_traits_macro_roc_auc"]
        val_metrics["teacher_approx_size_mb"] = teacher_info["approx_fp32_size_mb"]

    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_origin": artifact_origin,
        "normalization": "imagenet",
        "backbone": resolved_backbone,
        "distilled_from_teacher": teacher_info is not None,
        "teacher": teacher_info,
        "runtime_verifier": runtime_backend,
        "onnx_file": onnx_path.name,
        "onnx_size_mb": round(float(onnx_size_mb), 4),
        "cpu_single_image_latency_ms": round(float(latency_ms), 2),
        "n_images": int(len(df)),
        "n_phash_clusters": int(len(set(clusters.values()))),
        "cv_scheme": "StratifiedGroupKFold(n_splits=5, group=dHashCluster)",
        "val_metrics": val_metrics,
    }


def _run_model_batch(
    inputs: np.ndarray,
    onnx_path: Path,
    sess: Any | None,
    torch_model: nn.Module | None,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if torch_model is not None and device.type == "cuda":
        with torch.no_grad():
            paw, tr, emb, ood = torch_model(torch.from_numpy(inputs).to(device))
            return paw.cpu().numpy(), tr.cpu().numpy(), emb.cpu().numpy(), ood.cpu().numpy()
    if sess is not None:
        paw, tr, emb, ood = sess.run(None, {"image": inputs})
        return np.asarray(paw), np.asarray(tr), np.asarray(emb), np.asarray(ood)
    if torch_model is not None:
        with torch.no_grad():
            paw, tr, emb, ood = torch_model(torch.from_numpy(inputs))
            return paw.numpy(), tr.numpy(), emb.numpy(), ood.numpy()
    raise RuntimeError(f"No runtime available to evaluate {onnx_path}")


def extract_adoption_visual_features(
    df: pd.DataFrame,
    adoption_images_dir: Path | None,
    onnx_path: Path,
    max_batch: int = 64,
) -> pd.DataFrame:
    """Extract Model 2 visual quality predictions for adoption rows with available photos."""
    n = len(df)
    paw_col = np.full(n, VISUAL_DEFAULT_PAWPULARITY, dtype=np.float64)
    blur_col = np.full(n, VISUAL_DEFAULT_BLUR, dtype=np.float64)
    eyes_col = np.full(n, VISUAL_DEFAULT_EYES, dtype=np.float64)
    face_col = np.full(n, VISUAL_DEFAULT_FACE, dtype=np.float64)
    has_col = np.zeros(n, dtype=np.float64)

    if adoption_images_dir is None or not adoption_images_dir.exists() or "PetID" not in df.columns:
        return pd.DataFrame(
            {
                "vision_pawpularity": paw_col,
                "vision_blur_prob": blur_col,
                "vision_eyes_prob": eyes_col,
                "vision_face_prob": face_col,
                "has_vision_score": has_col,
            }
        )

    valid_indices: list[int] = []
    valid_paths: list[Path] = []
    for idx, pid in enumerate(df["PetID"].astype(str)):
        cand = adoption_images_dir / f"{pid}-1.jpg"
        if cand.exists():
            valid_indices.append(idx)
            valid_paths.append(cand)

    if not valid_paths:
        return pd.DataFrame(
            {
                "vision_pawpularity": paw_col,
                "vision_blur_prob": blur_col,
                "vision_eyes_prob": eyes_col,
                "vision_face_prob": face_col,
                "has_vision_score": has_col,
            }
        )

    eyes_idx = PAWPULARITY_TRAITS.index("Eyes")
    face_idx = PAWPULARITY_TRAITS.index("Face")
    blur_idx = PAWPULARITY_TRAITS.index("Blur")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_model = _LAST_TRAINED_MODELS.get(str(onnx_path.resolve()))
    if torch_model is not None and device.type == "cuda":
        torch_model = torch_model.to(device).eval()
        sess = None
    else:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]) if ort is not None else None

    for start in range(0, len(valid_paths), max_batch):
        batch_tensors = []
        batch_row_ids = []
        for row_i, p in zip(valid_indices[start : start + max_batch], valid_paths[start : start + max_batch]):
            try:
                with Image.open(p) as im:
                    batch_tensors.append(preprocess_pil_image(im))
                batch_row_ids.append(row_i)
            except Exception:
                continue
        if not batch_tensors:
            continue
        arr = np.stack(batch_tensors, axis=0).astype(np.float32)
        paw_out, tr_logits, _emb, _ood = _run_model_batch(arr, onnx_path, sess, torch_model, device)
        tr_probs = 1.0 / (1.0 + np.exp(-np.clip(tr_logits, -50.0, 50.0)))
        for k, row_i in enumerate(batch_row_ids):
            paw_col[row_i] = float(np.clip(paw_out[k, 0], 1.0, 100.0))
            eyes_col[row_i] = float(tr_probs[k, eyes_idx])
            face_col[row_i] = float(tr_probs[k, face_idx])
            blur_col[row_i] = float(tr_probs[k, blur_idx])
            has_col[row_i] = 1.0

    if torch_model is not None and device.type == "cuda":
        torch_model.to("cpu").eval()

    print(f"[vision_model] Extracted visual features for {int(has_col.sum()):,}/{n:,} adoption listings.")
    return pd.DataFrame(
        {
            "vision_pawpularity": paw_col,
            "vision_blur_prob": blur_col,
            "vision_eyes_prob": eyes_col,
            "vision_face_prob": face_col,
            "has_vision_score": has_col,
        }
    )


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
    visual_features_df: pd.DataFrame | None = None,
    max_items: int = 300,
    max_thumbs_per_species: int = 12,
) -> dict[str, Any]:
    """Build compact quantized int8 index + up to 24 credited 240x240 JPEG thumbnails."""
    from furfund_ml.adoption_model import extract_adoption_features, predict_adoption_from_json

    df = pd.read_csv(adoption_csv)
    X = extract_adoption_features(
        df,
        tfidf_model=adoption_model_dict.get("tfidf_model"),
        visual_features=visual_features_df,
    )
    _raw, cal_risk = predict_adoption_from_json(adoption_model_dict, X)
    df = df.copy()
    df["long_stay_risk"] = cal_risk
    if "PhotoAmt" in df.columns:
        with_photos = df[pd.to_numeric(df["PhotoAmt"], errors="coerce").fillna(0) > 0]
        if len(with_photos) >= min(20, max_items):
            df = with_photos
    df_sorted = df.sort_values("long_stay_risk", ascending=False).reset_index(drop=True)
    held_out_df = df_sorted.iloc[max_items:].reset_index(drop=True)
    df = df_sorted.head(max_items).reset_index(drop=True)

    fallback_pool: list[Path] = []
    if fallback_images_dir is not None and fallback_images_dir.exists():
        fallback_pool = sorted(fallback_images_dir.glob("*.jpg"))[:max_items]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]) if ort is not None else None
    torch_fallback = None if sess is not None else _LAST_TRAINED_MODELS.get(str(onnx_path.resolve()))
    thumbs_dir = out_path.parent / "twin_thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    saved_thumbs = {"Dog": 0, "Cat": 0}

    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        pet_id = str(row.get("PetID", f"pet_{idx}"))
        species = "Dog" if int(row.get("Type", 1)) == 1 else "Cat"
        img_path: Path | None = None
        is_real_adoption_img = False
        if adoption_images_dir is not None and adoption_images_dir.exists():
            cand = adoption_images_dir / f"{pet_id}-1.jpg"
            if cand.exists():
                img_path = cand
                is_real_adoption_img = True
        if img_path is None and fallback_pool:
            img_path = fallback_pool[idx % len(fallback_pool)]

        thumb_file: str | None = None
        if img_path is not None and img_path.exists():
            with Image.open(img_path) as im:
                inp = preprocess_pil_image(im)[None, ...]
                if (is_real_adoption_img or artifact_origin != "kaggle_trained") and saved_thumbs[species] < max_thumbs_per_species:
                    thumb = im.convert("RGB")
                    tw, th = thumb.size
                    side = min(tw, th)
                    crop = thumb.crop(((tw - side) // 2, (th - side) // 2, (tw + side) // 2, (th + side) // 2))
                    crop = crop.resize((240, 240), Image.Resampling.LANCZOS)
                    thumb_name = f"{pet_id}.jpg"
                    crop.save(thumbs_dir / thumb_name, format="JPEG", quality=82)
                    thumb_file = f"twin_thumbs/{thumb_name}"
                    saved_thumbs[species] += 1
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
                "species": species,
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
                "thumb_file": thumb_file,
                "credit": "PetFinder.my starter dataset" if thumb_file else None,
            }
        )

    # Save up to 1 held-out Dog and 1 held-out Cat photo (not in twin_index)
    # so live demo judges can test real non-duplicate photos that pass the OOD gate.
    demo_samples_saved = 0
    if adoption_images_dir is not None and adoption_images_dir.exists() and len(held_out_df) > 0:
        demo_dir = out_path.parent / "demo_samples"
        saved_demo: dict[str, bool] = {"Dog": False, "Cat": False}
        for _didx, drow in held_out_df.iterrows():
            sp = "Dog" if int(drow.get("Type", 1)) == 1 else "Cat"
            if saved_demo[sp]:
                continue
            dpid = str(drow.get("PetID", ""))
            dcand = adoption_images_dir / f"{dpid}-1.jpg"
            if not dcand.exists():
                continue
            try:
                with Image.open(dcand) as dim:
                    drgb = dim.convert("RGB")
                    dw, dh = drgb.size
                    dside = min(dw, dh)
                    dcrop = drgb.crop(((dw - dside) // 2, (dh - dside) // 2, (dw + dside) // 2, (dh + dside) // 2))
                    dcrop = dcrop.resize((320, 320), Image.Resampling.LANCZOS)
                    demo_dir.mkdir(parents=True, exist_ok=True)
                    dcrop.save(demo_dir / f"sample_{sp.lower()}.jpg", format="JPEG", quality=88)
                    saved_demo[sp] = True
                    demo_samples_saved += 1
            except Exception:
                continue
            if saved_demo["Dog"] and saved_demo["Cat"]:
                break

    payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_origin": artifact_origin,
        "embedding_dim": 128,
        "quantization": "symmetric_int8",
        "count": len(records),
        "thumb_count": saved_thumbs["Dog"] + saved_thumbs["Cat"],
        "demo_samples_count": demo_samples_saved,
        "pets": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload
