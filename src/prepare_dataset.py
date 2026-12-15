"""Prepare, clean, stratify-split (70/15/15), and visualize the currency dataset."""

from __future__ import annotations

import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
RAW_IMAGES_DIR = RAW_DIR / "images"
RAW_LABELS_DIR = RAW_DIR / "labels"
DATA_YAML_PATH = RAW_DIR / "data.yaml"
DATASET_DIR = PROJECT_ROOT / "dataset"
CHART_OUTPUT_PATH = PROJECT_ROOT / "docs" / "dataset_distribution.png"


def load_class_names(yaml_path: Path) -> List[str]:
    """Load and normalize YOLO class names from data.yaml without extra deps."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing data.yaml at {yaml_path}")

    raw_names: List[str] = []
    in_names_block = False
    for raw_line in yaml_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("names:"):
            inline = line.split(":", 1)[1].strip()
            if inline.startswith("[") and inline.endswith("]"):
                items = [x.strip().strip("'\"") for x in inline[1:-1].split(",")]
                raw_names.extend(x for x in items if x)
                break
            in_names_block = True
            continue
        if in_names_block:
            if line.startswith("-"):
                item = line[1:].strip().strip("'\"")
                if item:
                    raw_names.append(item)
            elif ":" in line:
                break

    if not raw_names:
        raise ValueError(f"Could not parse 'names' list from {yaml_path}")

    # Synchronize with team convention in khoa/ (e.g., '001000' -> '1000')
    return [str(int(name)) for name in raw_names]


def inspect_and_filter_raw_data(
    class_names: List[str],
) -> Tuple[Dict[str, List[Path]], Counter, int]:
    """Validate raw images and YOLO labels, returning valid paths per class."""
    if not RAW_IMAGES_DIR.exists() or not RAW_LABELS_DIR.exists():
        raise FileNotFoundError("Missing dataset/raw/images or dataset/raw/labels")

    image_files = sorted(p for p in RAW_IMAGES_DIR.iterdir() if p.is_file())
    valid_by_class: Dict[str, List[Path]] = defaultdict(list)
    rejection_reasons: Counter = Counter()

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            rejection_reasons["Ảnh lỗi / không đọc được (cv2.imread trả về None)"] += 1
            continue

        label_path = RAW_LABELS_DIR / f"{img_path.stem}.txt"
        if not label_path.exists():
            rejection_reasons["Thiếu file nhãn (.txt)"] += 1
            continue

        lines = [
            ln.strip()
            for ln in label_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if not lines:
            rejection_reasons["File nhãn rỗng"] += 1
            continue

        class_ids = set()
        invalid_format = False
        for line in lines:
            parts = line.split()
            try:
                cls_id = int(parts[0])
            except (IndexError, ValueError):
                invalid_format = True
                break
            if cls_id < 0 or cls_id >= len(class_names):
                invalid_format = True
                break
            class_ids.add(cls_id)

        if invalid_format:
            rejection_reasons["Định dạng nhãn hoặc class ID không hợp lệ"] += 1
            continue

        if len(class_ids) > 1:
            rejection_reasons["Nhiều mệnh giá khác nhau trong cùng khung hình"] += 1
            continue

        label_name = class_names[next(iter(class_ids))]
        valid_by_class[label_name].append(img_path)

    return valid_by_class, rejection_reasons, len(image_files)


def stratified_split_and_copy(
    valid_by_class: Dict[str, List[Path]],
    class_names: List[str],
) -> Dict[str, Dict[str, int]]:
    """Split valid images 70/15/15 stratified by class and copy full-scene images."""
    all_paths: List[Path] = []
    all_labels: List[str] = []
    for cls_name in class_names:
        for path in valid_by_class.get(cls_name, []):
            all_paths.append(path)
            all_labels.append(cls_name)

    if not all_paths:
        raise RuntimeError("No valid images found after filtering.")

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        all_paths,
        all_labels,
        train_size=TRAIN_RATIO,
        stratify=all_labels,
        random_state=RANDOM_SEED,
    )
    val_relative = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        train_size=val_relative,
        stratify=temp_labels,
        random_state=RANDOM_SEED,
    )

    splits = {
        "train": (train_paths, train_labels),
        "val": (val_paths, val_labels),
        "test": (test_paths, test_labels),
    }

    counts: Dict[str, Dict[str, int]] = {
        cls_name: {"train": 0, "val": 0, "test": 0} for cls_name in class_names
    }

    for split_name, (paths, labels) in splits.items():
        split_dir = DATASET_DIR / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for cls_name in class_names:
            (split_dir / cls_name).mkdir(parents=True, exist_ok=True)

        for src_path, cls_name in zip(paths, labels):
            dst_path = split_dir / cls_name / src_path.name
            shutil.copy2(src_path, dst_path)
            counts[cls_name][split_name] += 1

    return counts


def print_statistics(
    total_raw: int,
    rejection_reasons: Counter,
    counts: Dict[str, Dict[str, int]],
    class_names: List[str],
) -> None:
    """Print dataset cleaning and split statistics table to terminal."""
    total_rejected = sum(rejection_reasons.values())
    total_valid = total_raw - total_rejected

    print("=" * 68)
    print("THỐNG KÊ CHUẨN BỊ DỮ LIỆU TIỀN TỆ VIỆT NAM")
    print("=" * 68)
    print(f"Tổng số ảnh ban đầu (dataset/raw/images): {total_raw}")
    print(f"Số ảnh hợp lệ giữ lại                   : {total_valid}")
    print(f"Số ảnh bị loại bỏ                       : {total_rejected}")
    if rejection_reasons:
        for reason, count in rejection_reasons.items():
            print(f"  - {reason}: {count}")
    print("-" * 68)
    print(f"{'Mệnh giá (VNĐ)':>16} | {'Train':>8} | {'Val':>8} | {'Test':>8} | {'Tổng':>8}")
    print("-" * 68)

    sum_train = sum_val = sum_test = 0
    for cls_name in class_names:
        c = counts[cls_name]
        row_total = c["train"] + c["val"] + c["test"]
        sum_train += c["train"]
        sum_val += c["val"]
        sum_test += c["test"]
        formatted_cls = f"{int(cls_name):,}".replace(",", ".")
        print(
            f"{formatted_cls:>16} | {c['train']:>8} | {c['val']:>8} | {c['test']:>8} | {row_total:>8}"
        )

    print("-" * 68)
    print(
        f"{'TỔNG CỘNG':>16} | {sum_train:>8} | {sum_val:>8} | {sum_test:>8} | {sum_train + sum_val + sum_test:>8}"
    )
    print("=" * 68)


def plot_distribution_chart(
    counts: Dict[str, Dict[str, int]],
    class_names: List[str],
    output_path: Path,
) -> None:
    """Save a 300-dpi bar chart of sample counts per denomination."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels_vn = [f"{int(cls):,}".replace(",", ".") for cls in class_names]
    totals = [
        counts[cls]["train"] + counts[cls]["val"] + counts[cls]["test"]
        for cls in class_names
    ]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(
        labels_vn,
        totals,
        color="#2E86AB",
        edgecolor="#1B4F72",
        linewidth=0.8,
        width=0.62,
    )

    for bar, total in zip(bars, totals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(totals) * 0.015,
            f"{total}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1B2631",
        )

    total_samples = sum(totals)
    ax.set_title(
        f"Phân bố số lượng mẫu theo từng mệnh giá tiền Việt Nam (Tổng: {total_samples} ảnh)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Mệnh giá (VNĐ)", fontsize=11, labelpad=10)
    ax.set_ylabel("Số lượng ảnh mẫu", fontsize=11, labelpad=10)
    ax.set_ylim(0, max(totals) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Đã lưu biểu đồ phân bố tại: {output_path}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    class_names = load_class_names(DATA_YAML_PATH)
    valid_by_class, rejection_reasons, total_raw = inspect_and_filter_raw_data(class_names)
    counts = stratified_split_and_copy(valid_by_class, class_names)
    print_statistics(total_raw, rejection_reasons, counts, class_names)
    plot_distribution_chart(counts, class_names, CHART_OUTPUT_PATH)


if __name__ == "__main__":
    main()
