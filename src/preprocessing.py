"""Currency image preprocessing and data augmentation module."""

from __future__ import annotations

import itertools
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

STANDARD_WIDTH = 600
TARGET_WIDTH = 256
TARGET_HEIGHT = 128
MIN_BANKNOTE_AREA_RATIO = 0.075


def order_quad_points(pts: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Clamp 4 vertices within image bounds and order [TL, TR, BR, BL]."""
    clamped = pts.reshape(4, 2).astype(np.float32)
    clamped[:, 0] = np.clip(clamped[:, 0], 0.0, float(img_w - 1))
    clamped[:, 1] = np.clip(clamped[:, 1], 0.0, float(img_h - 1))

    cx, cy = clamped.mean(axis=0)
    angles = np.arctan2(clamped[:, 1] - cy, clamped[:, 0] - cx)
    cw_ordered = clamped[np.argsort(angles)]

    # Rotate cyclic clockwise list so top-left (min x + y) is at index 0
    tl_idx = int(np.argmin(cw_ordered.sum(axis=1)))
    return np.roll(cw_ordered, -tl_idx, axis=0)


def _warp_quad(
    source_bgr: np.ndarray, quad_pts: np.ndarray, img_w: int, img_h: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Order quad vertices and warp so the longer banknote edge maps to TARGET_WIDTH."""
    ordered = order_quad_points(quad_pts, img_w, img_h)

    width_top = float(np.linalg.norm(ordered[1] - ordered[0]))
    width_bottom = float(np.linalg.norm(ordered[2] - ordered[3]))
    height_left = float(np.linalg.norm(ordered[3] - ordered[0]))
    height_right = float(np.linalg.norm(ordered[2] - ordered[1]))

    avg_w = 0.5 * (width_top + width_bottom)
    avg_h = 0.5 * (height_left + height_right)

    if avg_h > avg_w:
        dst_pts = np.array(
            [
                [0, TARGET_HEIGHT - 1],
                [0, 0],
                [TARGET_WIDTH - 1, 0],
                [TARGET_WIDTH - 1, TARGET_HEIGHT - 1],
            ],
            dtype=np.float32,
        )
    else:
        dst_pts = np.array(
            [
                [0, 0],
                [TARGET_WIDTH - 1, 0],
                [TARGET_WIDTH - 1, TARGET_HEIGHT - 1],
                [0, TARGET_HEIGHT - 1],
            ],
            dtype=np.float32,
        )

    matrix = cv2.getPerspectiveTransform(ordered, dst_pts)
    warped = cv2.warpPerspective(source_bgr, matrix, (TARGET_WIDTH, TARGET_HEIGHT))
    return warped, ordered


def _is_valid_banknote_crop(warped_bgr: np.ndarray) -> bool:
    """Reject empty desks, 1D wood grain, dark keyboards, and colorless objects."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 28.0:
        return False

    edge_density = float(np.count_nonzero(cv2.Canny(gray, 80, 180))) / float(gray.size)
    if edge_density < 0.08:
        return False

    gx = float(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).mean())
    gy = float(np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).mean())
    if max(gx, gy) <= 1e-6 or (min(gx, gy) / max(gx, gy)) < 0.50:
        return False

    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]
    if float(np.percentile(v_ch, 10)) < 40.0 and float(np.percentile(s_ch, 75)) < 50.0:
        return False

    if float(np.median(s_ch)) < 18.5:
        return False

    return True


def _find_tier1_quad(
    canny_closed: np.ndarray,
    img_w: int,
    img_h: int,
    clahe_bgr: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Tier 1: Find exact 4-corner polygon from Canny + MORPH_CLOSE contours."""
    contours, _ = cv2.findContours(
        canny_closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    img_area = float(img_w * img_h)
    for c in contours:
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if not (MIN_BANKNOTE_AREA_RATIO * img_area <= hull_area <= 0.90 * img_area):
            continue

        rect = cv2.minAreaRect(hull)
        (cx, cy), (w, h), _ = rect
        if min(w, h) <= 1.0:
            continue

        aspect_ratio = max(w, h) / min(w, h)
        if not (1.5 <= aspect_ratio <= 3.0):
            continue

        if (hull_area / (w * h)) < 0.80:
            continue

        if not (0.22 * img_w <= cx <= 0.78 * img_w and 0.22 * img_h <= cy <= 0.78 * img_h):
            continue

        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if (
                len(approx) == 4
                and cv2.isContourConvex(approx)
                and (cv2.contourArea(approx) / (w * h)) >= 0.78
            ):
                quad = approx.reshape(4, 2)
                if clahe_bgr is not None:
                    warped_cand, _ = _warp_quad(clahe_bgr, quad, img_w, img_h)
                    if not _is_valid_banknote_crop(warped_cand):
                        break
                return quad
    return None


def _fit_quad_from_hull(
    hull: np.ndarray, rw: float, rh: float
) -> Optional[np.ndarray]:
    """Fit a tight 4-corner convex quad to a hull (approxPolyDP, then 4-vertex subset)."""
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if (
            len(approx) == 4
            and cv2.isContourConvex(approx)
            and (cv2.contourArea(approx) / (rw * rh)) >= 0.75
        ):
            return approx.reshape(4, 2)

    poly = cv2.approxPolyDP(hull, 0.015 * peri, True).reshape(-1, 2)
    if 5 <= len(poly) <= 9:
        hull_area = cv2.contourArea(hull)
        best_quad: Optional[np.ndarray] = None
        best_area = 0.0
        for idx_combo in itertools.combinations(range(len(poly)), 4):
            cand = poly[list(idx_combo)].astype(np.float32)
            cand_cnt = cand.reshape(-1, 1, 2)
            area = cv2.contourArea(cand_cnt)
            if area > best_area and cv2.isContourConvex(cand.astype(np.int32)):
                best_area = area
                best_quad = cand
        if best_quad is not None and best_area >= 0.78 * hull_area:
            return best_quad

    return None


def _search_tier2_mask(
    closed_mask: np.ndarray,
    img_w: int,
    img_h: int,
    clahe_bgr: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Search a closed binary mask for a centered, non-edge-spanning currency hull."""
    contours, _ = cv2.findContours(closed_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    hulls = sorted((cv2.convexHull(c) for c in contours), key=cv2.contourArea, reverse=True)

    img_area = float(img_w * img_h)
    for hull in hulls:
        hull_area = cv2.contourArea(hull)
        if hull_area < MIN_BANKNOTE_AREA_RATIO * img_area:
            break
        if hull_area > 0.85 * img_area:
            continue

        bx, by, bw, bh = cv2.boundingRect(hull)
        spans_vert = by <= 3 and (by + bh) >= (img_h - 4)
        spans_horiz = bx <= 3 and (bx + bw) >= (img_w - 4)
        if spans_vert or spans_horiz:
            continue

        rect = cv2.minAreaRect(hull)
        (cx, cy), (w, h), _ = rect
        if min(w, h) <= 1.0:
            continue

        aspect_ratio = max(w, h) / min(w, h)
        if not (1.5 <= aspect_ratio <= 3.0):
            continue

        if (hull_area / (w * h)) < 0.78:
            continue

        if not (0.15 * img_w <= cx <= 0.85 * img_w and 0.18 * img_h <= cy <= 0.85 * img_h):
            continue

        fitted = _fit_quad_from_hull(hull, w, h)
        quad = fitted if fitted is not None else cv2.boxPoints(rect)
        if clahe_bgr is not None:
            warped_cand, _ = _warp_quad(clahe_bgr, quad, img_w, img_h)
            if not _is_valid_banknote_crop(warped_cand):
                continue
        return quad
    return None


def _find_tier2_quad(
    clahe_bgr: np.ndarray, blurred_gray: np.ndarray, img_w: int, img_h: int
) -> Optional[np.ndarray]:
    """Tier 2: LAB A/B Otsu mask with open+close cleanup, then Otsu + sensitive Canny."""
    lab = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2LAB)
    _, a_ch, b_ch = cv2.split(lab)

    border_mask = np.zeros((img_h, img_w), dtype=bool)
    pad = min(10, img_h // 4, img_w // 4)
    border_mask[:pad, :] = True
    border_mask[-pad:, :] = True
    border_mask[:, :pad] = True
    border_mask[:, -pad:] = True

    med_a = float(np.median(a_ch[border_mask]))
    med_b = float(np.median(b_ch[border_mask]))

    dist_ab = np.sqrt(
        (a_ch.astype(np.float32) - med_a) ** 2 + (b_ch.astype(np.float32) - med_b) ** 2
    )
    dist_norm = cv2.normalize(dist_ab, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dist_smooth = cv2.GaussianBlur(dist_norm, (5, 5), 0)
    _, otsu_mask = cv2.threshold(dist_smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k5 = np.ones((5, 5), np.uint8)
    otsu_clean = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, k5)
    otsu_clean = cv2.morphologyEx(otsu_clean, cv2.MORPH_CLOSE, k5)
    quad = _search_tier2_mask(otsu_clean, img_w, img_h, clahe_bgr=clahe_bgr)
    if quad is not None:
        return quad

    edges_sensitive = cv2.Canny(blurred_gray, 30, 100)
    combined = cv2.bitwise_or(otsu_clean, edges_sensitive)
    combined_closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k5)
    return _search_tier2_mask(combined_closed, img_w, img_h, clahe_bgr=clahe_bgr)


def _find_tier3_lab_quad(
    resized_bgr: np.ndarray,
    img_w: int,
    img_h: int,
    clahe_bgr: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Tier 3: Bilateral-smoothed LAB (L+A+B) Canny + RETR_LIST + convexHull."""
    smoothed = cv2.bilateralFilter(resized_bgr, d=9, sigmaColor=75, sigmaSpace=75)
    lab = cv2.cvtColor(smoothed, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)

    l_smooth = cv2.bilateralFilter(l_clahe, d=7, sigmaColor=50, sigmaSpace=50)
    a_blur = cv2.GaussianBlur(a_ch, (5, 5), 0)
    b_blur = cv2.GaussianBlur(b_ch, (5, 5), 0)

    edges_l = cv2.Canny(l_smooth, 70, 180)
    edges_a = cv2.Canny(a_blur, 15, 45)
    edges_b = cv2.Canny(b_blur, 15, 45)
    edges_lab = cv2.bitwise_or(edges_l, cv2.bitwise_or(edges_a, edges_b))

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    lab_closed = cv2.morphologyEx(edges_lab, cv2.MORPH_CLOSE, close_kernel)
    contours, _ = cv2.findContours(lab_closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    hulls = sorted((cv2.convexHull(c) for c in contours), key=cv2.contourArea, reverse=True)

    img_area = float(img_w * img_h)
    for hull in hulls:
        hull_area = cv2.contourArea(hull)
        if hull_area < MIN_BANKNOTE_AREA_RATIO * img_area:
            break
        if hull_area > 0.90 * img_area:
            continue

        rect = cv2.minAreaRect(hull)
        (cx, cy), (w, h), _ = rect
        if min(w, h) <= 1.0:
            continue

        aspect_ratio = max(w, h) / min(w, h)
        if not (1.45 <= aspect_ratio <= 3.1):
            continue

        if (hull_area / (w * h)) < 0.78:
            continue

        if not (0.15 * img_w <= cx <= 0.85 * img_w and 0.20 * img_h <= cy <= 0.85 * img_h):
            continue

        fitted = _fit_quad_from_hull(hull, w, h)
        if fitted is not None:
            if clahe_bgr is not None:
                warped_cand, _ = _warp_quad(clahe_bgr, fitted, img_w, img_h)
                if not _is_valid_banknote_crop(warped_cand):
                    continue
            return fitted, lab_closed

    return None, lab_closed


def _fallback_resize(clahe_bgr: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Tier 4: Rotate portrait images clockwise 90 deg, then resize directly to 256x128."""
    target = (
        cv2.rotate(clahe_bgr, cv2.ROTATE_90_CLOCKWISE)
        if img_h > img_w
        else clahe_bgr
    )
    return cv2.resize(target, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_AREA)


def preprocess_currency(image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Preprocess a BGR currency image into a normalized 256x128 BGR image.

    Args:
        image: Input BGR image array.

    Returns:
        Tuple ``(warped_img, debug_dict)`` with ``warped_img.shape == (128, 256, 3)``
        and ``debug_dict`` containing ``'clahe'``, ``'canny'``, ``'contour'``, and
        ``'tier'`` (``'tier1_quad'``, ``'tier2_color_rect'``, or ``'tier3_fallback'``).
    """
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Input image must be a non-empty 3-channel BGR numpy array.")

    # Step 1: Resize to width 600px + CLAHE on HSV V-channel
    orig_h, orig_w = image.shape[:2]
    scale = STANDARD_WIDTH / float(orig_w)
    img_w = STANDARD_WIDTH
    img_h = max(1, int(round(orig_h * scale)))
    interp = cv2.INTER_AREA if orig_w > STANDARD_WIDTH else cv2.INTER_LINEAR
    resized = cv2.resize(image, (img_w, img_h), interpolation=interp)

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v_clahe = clahe.apply(v_ch)
    clahe_bgr = cv2.cvtColor(cv2.merge([h_ch, s_ch, v_clahe]), cv2.COLOR_HSV2BGR)

    # Step 2: Grayscale -> GaussianBlur(5,5) -> Canny(50,150) + MORPH_CLOSE(7,7)
    gray = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2GRAY)
    blurred_gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred_gray, 50, 150)
    canny_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    contour_vis = clahe_bgr.copy()

    # Tier 1: Exact 4-corner polygon from Canny
    tier1_quad = _find_tier1_quad(canny_closed, img_w, img_h, clahe_bgr=clahe_bgr)
    if tier1_quad is not None:
        tier_label = "tier1_quad"
        warped_img, ordered = _warp_quad(clahe_bgr, tier1_quad, img_w, img_h)
        cv2.drawContours(
            contour_vis, [ordered.astype(np.int32).reshape(-1, 1, 2)], -1, (0, 255, 0), 3
        )
        for pt in ordered:
            cv2.circle(contour_vis, (int(round(pt[0])), int(round(pt[1]))), 6, (0, 0, 255), -1)
    else:
        # Tier 2: LAB A/B border distance Otsu + sensitive Canny
        tier2_quad = _find_tier2_quad(clahe_bgr, blurred_gray, img_w, img_h)
        if tier2_quad is not None:
            tier_label = "tier2_color_rect"
            warped_img, ordered = _warp_quad(clahe_bgr, tier2_quad, img_w, img_h)
            cv2.drawContours(
                contour_vis, [ordered.astype(np.int32).reshape(-1, 1, 2)], -1, (255, 0, 0), 3
            )
            for pt in ordered:
                cv2.circle(
                    contour_vis, (int(round(pt[0])), int(round(pt[1]))), 6, (0, 0, 255), -1
                )
        else:
            # Tier 3: LAB multi-channel (L+A+B) Canny + convexHull for faded off-center notes
            tier3_quad, lab_canny = _find_tier3_lab_quad(
                resized, img_w, img_h, clahe_bgr=clahe_bgr
            )
            if tier3_quad is not None:
                tier_label = "tier1_quad"
                canny_closed = lab_canny
                warped_img, ordered = _warp_quad(clahe_bgr, tier3_quad, img_w, img_h)
                cv2.drawContours(
                    contour_vis, [ordered.astype(np.int32).reshape(-1, 1, 2)], -1, (0, 255, 0), 3
                )
                for pt in ordered:
                    cv2.circle(
                        contour_vis, (int(round(pt[0])), int(round(pt[1]))), 6, (0, 0, 255), -1
                    )
            else:
                # Tier 4: Safe fallback rotate portrait to landscape, then resize directly
                tier_label = "tier3_fallback"
                warped_img = _fallback_resize(clahe_bgr, img_w, img_h)
                cv2.rectangle(contour_vis, (4, 4), (img_w - 5, img_h - 5), (0, 165, 255), 4)

    debug_dict: Dict[str, Any] = {
        "clahe": clahe_bgr,
        "canny": canny_closed,
        "contour": contour_vis,
        "tier": tier_label,
    }
    return warped_img, debug_dict


def augment_image(
    image: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    force_rotate_180: Optional[bool] = None,
) -> np.ndarray:
    """Create an augmented variant of a 256x128 BGR image.

    Applies optional 180-degree rotation (for upside-down banknote invariance),
    random slight rotation in [-8, +8] degrees, and slight brightness/contrast
    perturbation.
    """
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Input image must be a non-empty 3-channel BGR numpy array.")

    generator = rng if rng is not None else np.random.default_rng()
    do_flip_180 = (
        bool(force_rotate_180)
        if force_rotate_180 is not None
        else bool(generator.random() < 0.5)
    )
    base = cv2.rotate(image, cv2.ROTATE_180) if do_flip_180 else image

    h, w = base.shape[:2]
    angle = float(generator.uniform(-8.0, 8.0))
    rot_matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        base,
        rot_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    alpha = float(generator.uniform(0.88, 1.12))
    beta = float(generator.uniform(-15.0, 15.0))
    return cv2.convertScaleAbs(rotated, alpha=alpha, beta=beta)
