"""Dataset discovery, canonical schema normalization, and smoke dataset builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance

PAWPULARITY_TRAITS: list[str] = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]


@dataclass(frozen=True)
class DatasetPaths:
    """Resolved paths to Adoption Prediction and Pawpularity datasets."""

    adoption_csv: Path | None
    adoption_images_dir: Path | None
    pawpularity_csv: Path | None
    pawpularity_images_dir: Path | None
    source: str
    adoption_sentiment_dir: Path | None = None


def _first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def discover_datasets(data_dir: Path | None = None) -> DatasetPaths:
    """Auto-locate PetFinder Adoption Prediction and Pawpularity files."""
    roots: list[Path] = []
    if data_dir is not None:
        roots.append(Path(data_dir))
    roots.extend(
        [
            Path("/kaggle/input/competitions/petfinder-ai-fur-good"),
            Path("/kaggle/input/petfinder-ai-fur-good"),
            Path("/kaggle/input"),
        ]
    )

    adoption_csv: Path | None = None
    adoption_images_dir: Path | None = None
    adoption_sentiment_dir: Path | None = None
    pawpularity_csv: Path | None = None
    pawpularity_images_dir: Path | None = None

    for root in roots:
        if not root.exists():
            continue
        if adoption_csv is None:
            adoption_csv = _first_existing(
                [
                    root / "petfinder-adoption-prediction" / "train" / "train.csv",
                    root / "petfinder-adoption-prediction" / "train.csv",
                    root / "adoption" / "train.csv",
                ]
            )
            if adoption_csv is not None:
                adoption_images_dir = _first_existing(
                    [
                        adoption_csv.parent / "train_images",
                        root / "petfinder-adoption-prediction" / "train_images",
                    ]
                )
                adoption_sentiment_dir = _first_existing(
                    [
                        adoption_csv.parent / "train_sentiment",
                        root / "petfinder-adoption-prediction" / "train_sentiment",
                    ]
                )
        if pawpularity_csv is None:
            pawpularity_csv = _first_existing(
                [
                    root / "petfinder-pawpularity-score" / "train.csv",
                    root / "petfinder-pawpularity-contest" / "train.csv",
                    root / "pawpularity" / "train.csv",
                ]
            )
            if pawpularity_csv is not None:
                pawpularity_images_dir = _first_existing(
                    [
                        pawpularity_csv.parent / "train",
                        root / "petfinder-pawpularity-score" / "train",
                    ]
                )

    # Recursive header-based fallback for unexpected Kaggle archive nesting.
    if adoption_csv is None or pawpularity_csv is None:
        for root in roots:
            if not root.exists():
                continue
            for csv_path in sorted(root.rglob("train.csv")):
                try:
                    header_cols = set(pd.read_csv(csv_path, nrows=0).columns)
                except Exception:
                    continue
                if adoption_csv is None and {"AdoptionSpeed", "RescuerID"}.issubset(header_cols):
                    adoption_csv = csv_path
                    adoption_images_dir = _first_existing(
                        [csv_path.parent / "train_images", csv_path.parent.parent / "train_images"]
                    )
                    adoption_sentiment_dir = _first_existing(
                        [csv_path.parent / "train_sentiment", csv_path.parent.parent / "train_sentiment"]
                    )
                if pawpularity_csv is None and "Pawpularity" in header_cols:
                    pawpularity_csv = csv_path
                    pawpularity_images_dir = _first_existing(
                        [csv_path.parent / "train", csv_path.parent.parent / "train"]
                    )
                if adoption_csv is not None and pawpularity_csv is not None:
                    break
            if adoption_csv is not None and pawpularity_csv is not None:
                break

    return DatasetPaths(
        adoption_csv=adoption_csv,
        adoption_images_dir=adoption_images_dir,
        adoption_sentiment_dir=adoption_sentiment_dir,
        pawpularity_csv=pawpularity_csv,
        pawpularity_images_dir=pawpularity_images_dir,
        source="discovered" if (adoption_csv or pawpularity_csv) else "missing",
    )


def normalize_pawpularity_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize `Focus` vs `Subject Focus` and validate the 12 canonical traits."""
    out = df.copy()
    if "Subject Focus" not in out.columns and "Focus" in out.columns:
        out = out.rename(columns={"Focus": "Subject Focus"})
    missing = [col for col in PAWPULARITY_TRAITS if col not in out.columns]
    if missing:
        raise ValueError(f"Missing canonical Pawpularity trait columns: {missing}")
    for col in PAWPULARITY_TRAITS:
        out[col] = out[col].astype(int)
    return out


def _draw_synthetic_pet(rng: np.random.Generator, size: int = 128) -> Image.Image:
    """Draw a pet-like synthetic RGB patch with varied spatial gradients for smoke tests."""
    # Random gradient background so each synthetic image has a distinct dHash.
    grad = np.linspace(0, 1, size, dtype=np.float32)
    gx, gy = np.meshgrid(grad, grad)
    c1 = rng.integers(50, 220, size=3).astype(np.float32)
    c2 = rng.integers(50, 220, size=3).astype(np.float32)
    w = float(rng.uniform(0.0, 1.0))
    mix = w * gx + (1.0 - w) * gy
    bg_arr = np.clip(c1[None, None, :] * (1.0 - mix[..., None]) + c2[None, None, :] * mix[..., None], 0, 255)
    img = Image.fromarray(bg_arr.astype(np.uint8), mode="RGB")

    draw = ImageDraw.Draw(img)
    cx = int(rng.integers(48, 80))
    cy = int(rng.integers(52, 82))
    r = int(rng.integers(24, 38))
    body_color = tuple(int(x) for x in rng.integers(30, 190, size=3))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=body_color)
    draw.polygon([(cx - r, cy - 8), (cx - r + 10, cy - r - 14), (cx - 6, cy - r + 4)], fill=body_color)
    draw.polygon([(cx + r, cy - 8), (cx + r - 10, cy - r - 14), (cx + 6, cy - r + 4)], fill=body_color)
    # Random fur patches so orientation/edges differ strongly across images.
    for _ in range(3):
        px = int(rng.integers(12, size - 24))
        py = int(rng.integers(12, size - 24))
        patch_c = tuple(int(x) for x in rng.integers(20, 230, size=3))
        draw.rectangle((px, py, px + int(rng.integers(10, 28)), py + int(rng.integers(10, 28))), fill=patch_c)
    draw.ellipse((cx - 14, cy - 10, cx - 5, cy - 1), fill=(20, 20, 20))
    draw.ellipse((cx + 5, cy - 10, cx + 14, cy - 1), fill=(20, 20, 20))
    return img


def generate_smoke_dataset(
    out_dir: Path,
    n_adoption: int = 240,
    n_pawpularity: int = 96,
    seed: int = 42,
) -> DatasetPaths:
    """Generate schema-accurate synthetic datasets strictly for `--smoke` runs."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)

    adopt_dir = out_dir / "petfinder-adoption-prediction"
    adopt_img_dir = adopt_dir / "train_images"
    paw_dir = out_dir / "petfinder-pawpularity-score"
    paw_img_dir = paw_dir / "train"
    adopt_img_dir.mkdir(parents=True, exist_ok=True)
    paw_img_dir.mkdir(parents=True, exist_ok=True)

    # Rescuer pool smaller than n_adoption so RescuerID grouping is exercised.
    rescuers = [f"rescuer_{i:03d}" for i in range(max(12, n_adoption // 8))]
    rescuer_bias = {r: float(rng.normal(0.0, 0.8)) for r in rescuers}
    rescuer_col = [rescuers[int(i)] for i in rng.integers(0, len(rescuers), size=n_adoption)]

    pet_types = rng.choice([1, 2], size=n_adoption, p=[0.52, 0.48])
    ages = np.clip(rng.exponential(14.0, size=n_adoption).astype(int), 1, 144)
    breed1 = rng.choice([307, 266, 265, 299, 109], size=n_adoption)
    breed2 = np.where(rng.random(n_adoption) < 0.45, 0, rng.choice([307, 266, 0], size=n_adoption))
    gender = rng.choice([1, 2, 3], size=n_adoption, p=[0.44, 0.44, 0.12])
    maturity = rng.choice([1, 2, 3], size=n_adoption, p=[0.25, 0.55, 0.20])
    fur = rng.choice([1, 2, 3], size=n_adoption, p=[0.50, 0.35, 0.15])
    vaccinated = rng.choice([1, 2, 3], size=n_adoption, p=[0.50, 0.35, 0.15])
    dewormed = rng.choice([1, 2, 3], size=n_adoption, p=[0.55, 0.30, 0.15])
    sterilized = rng.choice([1, 2, 3], size=n_adoption, p=[0.38, 0.48, 0.14])
    health = rng.choice([1, 2, 3], size=n_adoption, p=[0.86, 0.11, 0.03])
    quantity = rng.choice([1, 2, 3], size=n_adoption, p=[0.80, 0.15, 0.05])
    fee = np.where(rng.random(n_adoption) < 0.65, 0, rng.choice([20, 50, 100, 150], size=n_adoption))
    photo_amt = np.clip(rng.poisson(3.2, size=n_adoption), 0, 12)
    video_amt = np.where(rng.random(n_adoption) < 0.12, 1, 0)

    snippets = [
        "Friendly playful rescue puppy vaccinated and loves kids.",
        "Urgent medical care needed for rescued stray cat recovering from injury.",
        "Sweet shy senior dog waiting for a patient home.",
        "Healthy energetic kitten looking for a forever family.",
    ]
    descriptions = [
        f"{snippets[int(i % len(snippets))]} Profile #{i}."
        + (" Needs urgent sponsor support." if i % 5 == 0 else "")
        for i in range(n_adoption)
    ]

    # Signal for long-stay risk (AdoptionSpeed == 4) with genuine rescuer effect.
    logit = (
        0.025 * ages
        + 0.75 * (sterilized == 2).astype(float)
        + 0.45 * (vaccinated == 2).astype(float)
        + 0.85 * (health > 1).astype(float)
        - 0.20 * np.minimum(photo_amt, 5)
        + np.array([rescuer_bias[r] for r in rescuer_col])
        - 1.35
    )
    prob_long = 1.0 / (1.0 + np.exp(-logit))
    is_long = rng.random(n_adoption) < prob_long
    other_speed = rng.choice([1, 2, 3], size=n_adoption, p=[0.25, 0.40, 0.35])
    adoption_speed = np.where(is_long, 4, other_speed)

    pet_ids = [f"smoke_pet_{i:04d}" for i in range(n_adoption)]
    adopt_df = pd.DataFrame(
        {
            "Type": pet_types,
            "Name": [f"Pet_{i}" for i in range(n_adoption)],
            "Age": ages,
            "Breed1": breed1,
            "Breed2": breed2,
            "Gender": gender,
            "Color1": rng.integers(1, 8, size=n_adoption),
            "Color2": rng.integers(0, 8, size=n_adoption),
            "Color3": 0,
            "MaturitySize": maturity,
            "FurLength": fur,
            "Vaccinated": vaccinated,
            "Dewormed": dewormed,
            "Sterilized": sterilized,
            "Health": health,
            "Quantity": quantity,
            "Fee": fee,
            "State": rng.choice([41326, 41401, 41327], size=n_adoption),
            "RescuerID": rescuer_col,
            "VideoAmt": video_amt,
            "Description": descriptions,
            "PetID": pet_ids,
            "PhotoAmt": photo_amt,
            "AdoptionSpeed": adoption_speed,
        }
    )
    adopt_csv = adopt_dir / "train.csv"
    adopt_df.to_csv(adopt_csv, index=False)

    # Pawpularity dataset with ~12 intentional near-duplicate image pairs.
    paw_ids = [f"smoke_paw_{i:04d}" for i in range(n_pawpularity)]
    traits_mat = rng.binomial(1, 0.35, size=(n_pawpularity, len(PAWPULARITY_TRAITS)))
    paw_scores = np.clip(
        35.0
        + 12.0 * traits_mat[:, 0]
        + 10.0 * traits_mat[:, 1]
        - 14.0 * traits_mat[:, -1]
        + rng.normal(0, 8.0, size=n_pawpularity),
        1.0,
        100.0,
    ).round(2)

    paw_df = pd.DataFrame(traits_mat, columns=PAWPULARITY_TRAITS)
    paw_df.insert(0, "Id", paw_ids)
    paw_df["Pawpularity"] = paw_scores
    paw_csv = paw_dir / "train.csv"
    paw_df.to_csv(paw_csv, index=False)

    base_images: dict[int, Image.Image] = {}
    dup_pairs = min(12, n_pawpularity // 4)
    for i, pid in enumerate(paw_ids):
        if i >= n_pawpularity - dup_pairs:
            # Near-duplicate of an early image with slight brightness/resize perturbation.
            src = base_images[i - (n_pawpularity - dup_pairs)]
            img = ImageEnhance.Brightness(src).enhance(1.03)
        else:
            img = _draw_synthetic_pet(rng)
            base_images[i] = img
        img.save(paw_img_dir / f"{pid}.jpg", format="JPEG", quality=92)

    return DatasetPaths(
        adoption_csv=adopt_csv,
        adoption_images_dir=adopt_img_dir,
        pawpularity_csv=paw_csv,
        pawpularity_images_dir=paw_img_dir,
        source="smoke_synthetic",
    )
