"""Visual test script for currency preprocessing pipeline."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    TARGET_HEIGHT,
    TARGET_WIDTH,
    augment_image,
    preprocess_currency,
)

TRAIN_DIR = PROJECT_ROOT / "dataset" / "train"
OUTPUT_DEMO_PATH = PROJECT_ROOT / "docs" / "preprocessing_steps_demo.png"
RANDOM_SEED = 42
NUM_SAMPLES = 5


def select_sample_images(
    train_dir: Path, num_samples: int = NUM_SAMPLES, seed: int = RANDOM_SEED
) -> List[Tuple[str, Path]]:
    """Select one random image each from distinct denomination folders."""
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    rng = random.Random(seed)
    class_dirs = sorted(
        (d for d in train_dir.iterdir() if d.is_dir()),
        key=lambda d: int(d.name),
    )
    chosen_dirs = rng.sample(class_dirs, k=min(num_samples, len(class_dirs)))

    samples: List[Tuple[str, Path]] = []
    for cls_dir in sorted(chosen_dirs, key=lambda d: int(d.name)):
        images = sorted(p for p in cls_dir.iterdir() if p.is_file())
        if images:
            samples.append((cls_dir.name, rng.choice(images)))
    return samples


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    samples = select_sample_images(TRAIN_DIR)
    if not samples:
        raise RuntimeError("No sample images found in dataset/train/")

    col_titles = [
        "Ảnh gốc",
        "CLAHE (Kênh V)",
        "Biên Canny + Closing",
        "Khung 4 góc Contour",
        f"Duỗi phẳng {TARGET_WIDTH}x{TARGET_HEIGHT}",
    ]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 5, figsize=(18, 3.2 * n_rows))
    if n_rows == 1:
        axes = [axes]

    for row_idx, (label, img_path) in enumerate(samples):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")

        warped, debug = preprocess_currency(bgr)
        aug = augment_image(warped)
        expected_shape = (TARGET_HEIGHT, TARGET_WIDTH, 3)
        assert warped.shape == expected_shape, f"Unexpected warped shape: {warped.shape}"
        assert aug.shape == expected_shape, f"Unexpected augmented shape: {aug.shape}"

        stages = [
            (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None),
            (cv2.cvtColor(debug["clahe"], cv2.COLOR_BGR2RGB), None),
            (debug["canny"], "gray"),
            (cv2.cvtColor(debug["contour"], cv2.COLOR_BGR2RGB), None),
            (cv2.cvtColor(warped, cv2.COLOR_BGR2RGB), None),
        ]

        formatted_label = f"{int(label):,}".replace(",", ".")
        print(
            f"[{row_idx + 1}] Mệnh giá {formatted_label}đ | File: {img_path.name} "
            f"| Gốc: {bgr.shape} -> Warped: {warped.shape} | Augmented: {aug.shape}"
        )

        for col_idx, (img_disp, cmap) in enumerate(stages):
            ax = axes[row_idx][col_idx]
            ax.imshow(img_disp, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(
                    f"{formatted_label}đ\n({img_path.name})",
                    fontsize=9.5,
                    fontweight="bold",
                )

    fig.suptitle(
        "Minh họa các bước tiền xử lý ảnh tiền tệ Việt Nam",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    OUTPUT_DEMO_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DEMO_PATH, dpi=300)
    plt.close(fig)
    print(f"Đã lưu ảnh minh họa các bước tiền xử lý tại: {OUTPUT_DEMO_PATH}")


if __name__ == "__main__":
    main()
