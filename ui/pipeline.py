"""Backend pipeline, asset helpers, and media decoders for the VND Scanner demo."""

from __future__ import annotations

import base64
import hashlib
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from src.predict import EXTRACTORS, MODEL_NAMES
from src.preprocessing import TARGET_HEIGHT, TARGET_WIDTH, preprocess_currency

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
LOGO_PATH = ASSETS_DIR / "hcmute_logo.png"
HERO_BG_PATH = ASSETS_DIR / "hero_bg.jpg"
STYLES_PATH = ASSETS_DIR / "styles.css"

INPUT_MODES = ("Tải ảnh", "Webcam", "Video")
INPUT_MODE_ICONS: Dict[str, str] = {
    "Tải ảnh": "📁 Tải ảnh",
    "Webcam": "📷 Webcam",
    "Video": "🎞️ Video",
}
INPUT_HINTS: Dict[str, str] = {
    "Tải ảnh": "Kéo thả hoặc chọn ảnh tờ tiền Việt Nam (.jpg, .jpeg, .png, .bmp, .webp)",
    "Webcam": "Đưa tờ tiền vào khung hình và nhấn nút biểu tượng máy ảnh",
    "Video": "Chọn video chứa tờ tiền (.mp4, .avi, .mov, .mkv)",
}

MODEL_LABELS: Dict[str, str] = {
    name: name.upper().replace("_", " + ") for name in MODEL_NAMES
}

TIER_LABELS: Dict[str, str] = {
    "tier1_quad": "Tier 1 – Tách khung đa giác 4 góc (Canny / LAB)",
    "tier2_color_rect": "Tier 2 – Phân đoạn vùng màu LAB + Otsu",
    "tier3_fallback": "Tier 3 – Dự phòng (xoay & chuẩn hóa kích thước)",
    "skipped": "Bỏ qua tiền xử lý (ảnh đã chuẩn 256×128)",
}


def format_vnd(amount: int) -> str:
    """Format an integer VND denomination with dot thousand separators."""
    return f"{amount:,}".replace(",", ".") + " VNĐ"


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a 3-channel BGR image to RGB for Streamlit display."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


@st.cache_data(show_spinner=False)
def load_base64_asset(file_path_str: str, mtime: float = 0.0) -> str:
    """Read a binary image asset and return its base64 string, or empty if missing."""
    _ = mtime
    path = Path(file_path_str)
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def encode_image_data_uri(img: np.ndarray) -> str:
    """Encode an OpenCV BGR or grayscale image as a PNG data URI."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def decode_image_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    """Decode uploaded image bytes into a 3-channel BGR numpy array."""
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None
    return image


def read_video_frame(
    video_bytes: bytes, suffix: str, frame_ratio: float
) -> Tuple[Optional[np.ndarray], int, float]:
    """Extract a single BGR frame at ``frame_ratio`` from uploaded video bytes."""
    temp_path = ""
    cap: Optional[cv2.VideoCapture] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(video_bytes)
            temp_path = tmp.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            return None, 0, 0.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if total_frames > 0:
            target_idx = min(
                max(0, int(round(frame_ratio * (total_frames - 1)))),
                total_frames - 1,
            )
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)

        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return None, total_frames, fps
        return frame, total_frames, fps
    finally:
        if cap is not None:
            cap.release()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@st.cache_resource(show_spinner=False)
def load_cached_classifier(model_name: str, model_dir_str: str) -> Tuple[str, Any]:
    """Load and cache the trained OpenCV SVM or KNN model from disk."""
    classifier_type, _ = model_name.split("_", 1)
    model_path = Path(model_dir_str) / f"{model_name}.xml"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file mô hình tại '{model_path}'. "
            "Vui lòng tải thư mục models/ đặt vào artifacts/models/."
        )

    if classifier_type == "svm":
        return classifier_type, cv2.ml.SVM_load(str(model_path))
    return classifier_type, cv2.ml.KNearest_load(str(model_path))


def predict_denomination_from_bgr(
    warped_bgr: np.ndarray, model_name: str, model_dir: Path
) -> int:
    """Extract features from a 256x128 BGR image and predict denomination in VND."""
    _, feature_name = model_name.split("_", 1)
    extractor = EXTRACTORS[feature_name]

    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            temp_path = tmp.name
        if not cv2.imwrite(temp_path, warped_bgr):
            raise RuntimeError("Không thể ghi ảnh tạm để trích xuất đặc trưng.")
        features = extractor(temp_path).reshape(1, -1)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    classifier_type, model = load_cached_classifier(model_name, str(model_dir))
    if classifier_type == "svm":
        _, labels = model.predict(features)
    else:
        _, labels, _, _ = model.findNearest(features, model.getDefaultK())
    return int(labels[0, 0])


def run_optional_improvement(
    warped_bgr: np.ndarray, denomination: int
) -> Optional[Dict[str, Any]]:
    """Optional hook for Task 1.4 module if available; returns None otherwise."""
    try:
        from src.counterfeit import check_authenticity  # type: ignore
    except ImportError:
        return None

    return check_authenticity(warped_bgr, denomination)


def run_pipeline(
    input_bgr: np.ndarray, model_name: str, skip_preprocessing: bool
) -> Dict[str, Any]:
    """Run preprocessing, denomination prediction, and optional Task 1.4 hook."""
    start_time = time.perf_counter()

    if skip_preprocessing:
        warped_img = cv2.resize(
            input_bgr, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_AREA
        )
        gray = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
        debug_dict: Dict[str, Any] = {
            "clahe": warped_img,
            "canny": cv2.Canny(gray, 50, 150),
            "contour": warped_img,
            "tier": "skipped",
        }
    else:
        warped_img, debug_dict = preprocess_currency(input_bgr)

    denomination = predict_denomination_from_bgr(warped_img, model_name, MODEL_DIR)
    improvement_result = run_optional_improvement(warped_img, denomination)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    return {
        "input_bgr": input_bgr,
        "warped_bgr": warped_img,
        "debug": debug_dict,
        "denomination": denomination,
        "improvement": improvement_result,
        "elapsed_ms": elapsed_ms,
    }


def compute_input_signature(
    input_bgr: np.ndarray, source_name: str, model_name: str, skip_preprocessing: bool
) -> str:
    """Create a lightweight signature to detect when the input or settings change."""
    digest = hashlib.md5(input_bgr.tobytes()).hexdigest()
    return f"{digest}:{source_name}:{model_name}:{skip_preprocessing}"
