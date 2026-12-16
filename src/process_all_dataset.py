"""Batch-preprocess the currency dataset, generate train augmentations, and audit sheets."""

from __future__ import annotations

import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import TARGET_HEIGHT, TARGET_WIDTH, augment_image, preprocess_currency

DATASET_DIR = PROJECT_ROOT / "dataset"
PROCESSED_DIR = DATASET_DIR / "processed"
DOCS_DIR = PROJECT_ROOT / "docs"
AUDIT_CROPPED_PATH = DOCS_DIR / "audit_cropped_samples.png"
AUDIT_FALLBACK_PATH = DOCS_DIR / "audit_fallback_samples.png"

SPLITS = ("train", "val", "test")
TIERS = ("tier1_quad", "tier2_color_rect", "tier3_fallback")
RANDOM_SEED = 42
DARK_THRESHOLD = 35.0
BRIGHT_THRESHOLD = 230.0


def validate_output_image(
    img: np.ndarray, label_tag: str, brightness_warnings: List[str]
) -> None:
    """Verify exact (220, 500, 3) shape and warn on abnormal mean brightness."""
    expected_shape = (TARGET_HEIGHT, TARGET_WIDTH, 3)
    if img.shape != expected_shape:
        raise ValueError(
            f"Invalid output shape for {label_tag}: {img.shape} != {expected_shape}"
        )
    mean_luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    if mean_luma < DARK_THRESHOLD:
        brightness_warnings.append(f"Quá tối (mean={mean_luma:.1f}): {label_tag}")
    elif mean_luma > BRIGHT_THRESHOLD:
        brightness_warnings.append(f"Quá sáng (mean={mean_luma:.1f}): {label_tag}")


def print_tier_and_output_stats(
    tier_counts: Dict[str, Dict[str, int]],
    output_counts: Dict[str, Dict[str, int]],
    class_names: List[str],
    brightness_warnings: List[str],
) -> None:
    """Print per-class tier breakdown table and processed split totals."""
    print("=" * 94)
    print("BẢNG THỐNG KÊ PHÂN TẦNG TIỀN XỬ LÝ THEO TỪNG MỆNH GIÁ")
    print("=" * 94)
    print(
        f"{'Mệnh giá':>12} | {'Gốc':>5} | {'Tier 1 (Quad)':>16} | "
        f"{'Tier 2 (Color)':>16} | {'Tier 3 (Fallback)':>18} | {'Out (Tr/Va/Te)':>16}"
    )
    print("-" * 94)

    tot_raw = 0
    tot_tiers = {t: 0 for t in TIERS}
    tot_splits = {s: 0 for s in SPLITS}

    for cls in class_names:
        c1 = tier_counts[cls]["tier1_quad"]
        c2 = tier_counts[cls]["tier2_color_rect"]
        c3 = tier_counts[cls]["tier3_fallback"]
        cls_raw = c1 + c2 + c3
        tot_raw += cls_raw
        tot_tiers["tier1_quad"] += c1
        tot_tiers["tier2_color_rect"] += c2
        tot_tiers["tier3_fallback"] += c3

        o_tr = output_counts["train"].get(cls, 0)
        o_va = output_counts["val"].get(cls, 0)
        o_te = output_counts["test"].get(cls, 0)
        tot_splits["train"] += o_tr
        tot_splits["val"] += o_va
        tot_splits["test"] += o_te

        p1 = 100.0 * c1 / cls_raw if cls_raw else 0.0
        p2 = 100.0 * c2 / cls_raw if cls_raw else 0.0
        p3 = 100.0 * c3 / cls_raw if cls_raw else 0.0
        fmt_cls = f"{int(cls):,}".replace(",", ".")
        print(
            f"{fmt_cls:>12} | {cls_raw:>5} | {c1:>4} ({p1:>5.1f}%)   | "
            f"{c2:>4} ({p2:>5.1f}%)   | {c3:>5} ({p3:>5.1f}%)    | "
            f"{o_tr:>3}/{o_va:>2}/{o_te:>2}"
        )

    print("-" * 94)
    p1_all = 100.0 * tot_tiers["tier1_quad"] / tot_raw if tot_raw else 0.0
    p2_all = 100.0 * tot_tiers["tier2_color_rect"] / tot_raw if tot_raw else 0.0
    p3_all = 100.0 * tot_tiers["tier3_fallback"] / tot_raw if tot_raw else 0.0
    print(
        f"{'TỔNG CỘNG':>12} | {tot_raw:>5} | {tot_tiers['tier1_quad']:>4} ({p1_all:>5.1f}%)   | "
        f"{tot_tiers['tier2_color_rect']:>4} ({p2_all:>5.1f}%)   | "
        f"{tot_tiers['tier3_fallback']:>5} ({p3_all:>5.1f}%)    | "
        f"{tot_splits['train']}/{tot_splits['val']}/{tot_splits['test']}"
    )
    print("=" * 94)
    print(
        f"Tổng số ảnh đầu ra: train={tot_splits['train']}, "
        f"val={tot_splits['val']}, test={tot_splits['test']} "
        f"(Tổng={sum(tot_splits.values())} ảnh chuẩn {TARGET_WIDTH}x{TARGET_HEIGHT})"
    )

    if brightness_warnings:
        print(f"[CẢNH BÁO ĐỘ SÁNG] Phát hiện {len(brightness_warnings)} ảnh bất thường:")
        for w_msg in brightness_warnings[:10]:
            print(f"  - {w_msg}")
        if len(brightness_warnings) > 10:
            print(f"  ... và {len(brightness_warnings) - 10} ảnh khác.")
    else:
        print(
            f"Kiểm tra chất lượng ảnh đầu ra: 100% đúng kích thước "
            f"({TARGET_HEIGHT}, {TARGET_WIDTH}, 3), độ sáng ổn định."
        )


def save_cropped_audit_sheet(
    cropped_by_class: Dict[str, List[Tuple[str, Path, str]]],
    class_names: List[str],
    output_path: Path,
    seed: int = RANDOM_SEED,
) -> None:
    """Save a 9x4 contact sheet (18 pairs: 2 per denomination) for Tier 1 & Tier 2."""
    rng = random.Random(seed)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

    n_rows = len(class_names)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 2.5 * n_rows))
    if n_rows == 1:
        axes = [axes]

    for row_idx, cls in enumerate(class_names):
        pool = cropped_by_class.get(cls, [])
        chosen = rng.sample(pool, k=min(2, len(pool))) if pool else []
        fmt_cls = f"{int(cls):,}".replace(",", ".")

        for pair_idx in range(2):
            c_contour = pair_idx * 2
            c_warped = pair_idx * 2 + 1
            ax_left = axes[row_idx][c_contour]
            ax_right = axes[row_idx][c_warped]
            ax_left.set_xticks([])
            ax_left.set_yticks([])
            ax_right.set_xticks([])
            ax_right.set_yticks([])

            if pair_idx >= len(chosen):
                ax_left.set_title(f"{fmt_cls}đ: Không có mẫu cắt", fontsize=8)
                ax_right.axis("off")
                continue

            split_name, src_path, tier_label = chosen[pair_idx]
            bgr = cv2.imread(str(src_path))
            warped, dbg = preprocess_currency(bgr)

            ax_left.imshow(cv2.cvtColor(dbg["contour"], cv2.COLOR_BGR2RGB))
            ax_right.imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
            ax_left.set_title(
                f"{fmt_cls}đ | {split_name}/{src_path.name} ({tier_label})",
                fontsize=8,
                fontweight="bold",
            )
            ax_right.set_title(f"Kết quả {TARGET_WIDTH}x{TARGET_HEIGHT}", fontsize=8)

    fig.suptitle(
        "Kiểm tra trực quan 18 mẫu cắt khung thành công (2 mẫu/mệnh giá - Tier 1 & Tier 2)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Đã lưu lưới kiểm tra ảnh cắt khung tại: {output_path}")


def save_fallback_audit_sheet(
    fallback_pool: List[Tuple[str, str, Path]],
    output_path: Path,
    max_samples: int = 16,
    seed: int = RANDOM_SEED,
) -> None:
    """Save up to 16 fallback sample pairs [Original | 500x220] in an 8x4 grid."""
    rng = random.Random(seed)
    chosen = rng.sample(fallback_pool, k=min(max_samples, len(fallback_pool)))
    if not chosen:
        print("Không có ảnh nào rơi vào tier3_fallback để tạo audit_fallback_samples.png.")
        return

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    n_pairs = len(chosen)
    n_rows = (n_pairs + 1) // 2
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 2.6 * n_rows))
    if n_rows == 1:
        axes = [axes]

    for idx in range(n_rows * 2):
        r = idx // 2
        pair_col = idx % 2
        ax_orig = axes[r][pair_col * 2]
        ax_out = axes[r][pair_col * 2 + 1]
        ax_orig.set_xticks([])
        ax_orig.set_yticks([])
        ax_out.set_xticks([])
        ax_out.set_yticks([])

        if idx >= n_pairs:
            ax_orig.axis("off")
            ax_out.axis("off")
            continue

        split_name, cls_name, src_path = chosen[idx]
        bgr = cv2.imread(str(src_path))
        warped, _ = preprocess_currency(bgr)
        fmt_cls = f"{int(cls_name):,}".replace(",", ".")

        ax_orig.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax_out.imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
        ax_orig.set_title(
            f"{fmt_cls}đ | {split_name}/{src_path.name} (Gốc)",
            fontsize=8,
            fontweight="bold",
        )
        ax_out.set_title(f"Fallback {TARGET_WIDTH}x{TARGET_HEIGHT}", fontsize=8)

    fig.suptitle(
        f"Kiểm tra trực quan {n_pairs} mẫu Fallback (tier3_fallback)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Đã lưu lưới kiểm tra ảnh Fallback tại: {output_path}")


def write_labels_csv(processed_dir: Path = PROCESSED_DIR) -> None:
    """Generate labels.csv for train/val/test splits matching khoa/ CSV schema."""
    master_rows: List[Tuple[str, str, str]] = []

    for split in SPLITS:
        split_dir = processed_dir / split
        if not split_dir.exists():
            continue

        split_rows: List[Tuple[str, str]] = []
        class_dirs = sorted(
            (d for d in split_dir.iterdir() if d.is_dir()),
            key=lambda d: int(d.name),
        )
        for cls_dir in class_dirs:
            cls_name = cls_dir.name
            for img_path in sorted(p for p in cls_dir.iterdir() if p.is_file()):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                    continue
                rel_split_path = f"{cls_name}/{img_path.name}"
                split_rows.append((rel_split_path, cls_name))
                master_rows.append((split, f"{split}/{rel_split_path}", cls_name))

        split_csv = split_dir / "labels.csv"
        with split_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "denomination_vnd"])
            writer.writerows(split_rows)
        print(f"Đã tạo {split_csv} ({len(split_rows)} nhãn)")

    master_csv = processed_dir / "labels.csv"
    with master_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "filename", "denomination_vnd"])
        writer.writerows(master_rows)
    print(f"Đã tạo {master_csv} ({len(master_rows)} nhãn tổng hợp)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rng = np.random.default_rng(RANDOM_SEED)
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    tier_counts: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"tier1_quad": 0, "tier2_color_rect": 0, "tier3_fallback": 0}
    )
    output_counts: Dict[str, Dict[str, int]] = {s: {} for s in SPLITS}
    cropped_by_class: Dict[str, List[Tuple[str, Path, str]]] = defaultdict(list)
    fallback_pool: List[Tuple[str, str, Path]] = []
    brightness_warnings: List[str] = []

    for split in SPLITS:
        src_split_dir = DATASET_DIR / split
        dst_split_dir = PROCESSED_DIR / split
        if not src_split_dir.exists():
            raise FileNotFoundError(f"Missing directory: {src_split_dir}")

        class_dirs = sorted(
            (d for d in src_split_dir.iterdir() if d.is_dir()),
            key=lambda d: int(d.name),
        )
        for cls_dir in class_dirs:
            cls_name = cls_dir.name
            out_cls_dir = dst_split_dir / cls_name
            out_cls_dir.mkdir(parents=True, exist_ok=True)

            saved_count = 0
            for img_path in sorted(p for p in cls_dir.iterdir() if p.is_file()):
                bgr = cv2.imread(str(img_path))
                if bgr is None or bgr.size == 0:
                    print(f"[WARN] Bỏ qua ảnh lỗi: {img_path}")
                    continue

                warped, dbg = preprocess_currency(bgr)
                tier_label = str(dbg["tier"])
                tier_counts[cls_name][tier_label] += 1

                if tier_label in ("tier1_quad", "tier2_color_rect"):
                    cropped_by_class[cls_name].append((split, img_path, tier_label))
                else:
                    fallback_pool.append((split, cls_name, img_path))

                out_base = out_cls_dir / f"{img_path.stem}.jpg"
                validate_output_image(
                    warped, f"{split}/{cls_name}/{out_base.name}", brightness_warnings
                )
                cv2.imwrite(str(out_base), warped)
                saved_count += 1

                if split == "train":
                    for idx, flip_180 in enumerate((False, True), start=1):
                        aug_img = augment_image(
                            warped, rng=rng, force_rotate_180=flip_180
                        )
                        out_aug = out_cls_dir / f"{img_path.stem}_aug{idx}.jpg"
                        validate_output_image(
                            aug_img,
                            f"{split}/{cls_name}/{out_aug.name}",
                            brightness_warnings,
                        )
                        cv2.imwrite(str(out_aug), aug_img)
                        saved_count += 1

            output_counts[split][cls_name] = saved_count

    class_names = sorted(tier_counts.keys(), key=lambda x: int(x))
    write_labels_csv(PROCESSED_DIR)
    print_tier_and_output_stats(
        tier_counts, output_counts, class_names, brightness_warnings
    )
    save_cropped_audit_sheet(cropped_by_class, class_names, AUDIT_CROPPED_PATH)
    save_fallback_audit_sheet(fallback_pool, AUDIT_FALLBACK_PATH)


if __name__ == "__main__":
    main()
