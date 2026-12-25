"""Interactive Streamlit Web Demo for Vietnamese banknote recognition (Task 1.5)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st

from src.predict import MODEL_NAMES
from src.preprocessing import TARGET_HEIGHT, TARGET_WIDTH
from ui.pipeline import (
    HERO_BG_PATH,
    INPUT_HINTS,
    INPUT_MODE_ICONS,
    INPUT_MODES,
    LOGO_PATH,
    MODEL_LABELS,
    STYLES_PATH,
    TIER_LABELS,
    bgr_to_rgb,
    compute_image_signature,
    decode_image_bytes,
    encode_image_data_uri,
    format_vnd,
    load_base64_asset,
    read_video_frame,
    run_multi_model_pipeline,
)


def inject_custom_styles() -> None:
    """Load CSS from assets/styles.css and apply the dynamic hero background."""
    css_text = STYLES_PATH.read_text(encoding="utf-8") if STYLES_PATH.exists() else ""

    bg_mtime = HERO_BG_PATH.stat().st_mtime if HERO_BG_PATH.exists() else 0.0
    bg_b64 = load_base64_asset(str(HERO_BG_PATH), mtime=bg_mtime)
    if bg_b64:
        bg_rule = (
            ".stApp {"
            "background-image: linear-gradient(135deg, rgba(29, 53, 109, 0.52) 0%, "
            "rgba(82, 54, 111, 0.42) 55%, rgba(134, 57, 110, 0.34) 100%), "
            f'url("data:image/jpeg;base64,{bg_b64}"); '
            "background-size: cover; background-position: center; background-attachment: fixed;"
            "}"
        )
    else:
        bg_rule = (
            ".stApp { background: linear-gradient(135deg, #1D356D 0%, #52366F 48%, #86396E 82%, #C23E73 100%); }"
        )

    st.markdown(f"<style>\n{css_text}\n{bg_rule}\n</style>", unsafe_allow_html=True)


def render_top_left_logo() -> None:
    """Render the HCM-UTE school logo at the top-left of the left rail."""
    logo_mtime = LOGO_PATH.stat().st_mtime if LOGO_PATH.exists() else 0.0
    logo_b64 = load_base64_asset(str(LOGO_PATH), mtime=logo_mtime)
    if not logo_b64:
        return
    st.markdown(
        f'<div class="top-left-brand"><img src="data:image/png;base64,{logo_b64}" alt="HCM-UTE Logo" /></div>',
        unsafe_allow_html=True,
    )


def render_intermediate_gallery(result: Dict[str, Any]) -> None:
    """Render the 5 intermediate preprocessing step cards inside a horizontal row."""
    st.markdown('<div class="stage-heading">Minh họa 5 bước xử lý trung gian</div>', unsafe_allow_html=True)
    debug = result["debug"]
    stages = [
        ("1. Ảnh đầu vào", result["input_bgr"], True),
        ("2. Cân bằng sáng CLAHE", debug["clahe"], True),
        ("3. Biên Canny + Closing", debug["canny"], False),
        ("4. Khung 4 góc Contour", debug["contour"], True),
        (f"5. Chuẩn hóa {TARGET_WIDTH}×{TARGET_HEIGHT}", result["warped_bgr"], True),
    ]

    for col, (caption, img_arr, is_bgr) in zip(st.columns(len(stages)), stages):
        uri = encode_image_data_uri(img_arr)
        with col:
            if uri:
                st.markdown(
                    f'<div class="stage-card"><img src="{uri}" alt="{caption}" />'
                    f'<div class="stage-caption">{caption}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.image(bgr_to_rgb(img_arr) if is_bgr else img_arr, caption=caption, width="stretch")


@st.dialog("KẾT QUẢ NHẬN DẠNG MỆNH GIÁ TIỀN", width="large")
def show_result_dialog(result: Dict[str, Any]) -> None:
    """Display recognition results for one or more selected models in a modal dialog."""
    predictions = result.get("predictions", [])
    tier_key = str(result["debug"].get("tier", "tier3_fallback"))
    tier_desc = TIER_LABELS.get(tier_key, tier_key)

    if len(predictions) == 1:
        pred = predictions[0]
        banner_body = (
            f'<div class="modal-result-label">Mệnh giá dự đoán</div>'
            f'<div class="modal-denom-value">{format_vnd(pred["denomination"])}</div>'
            f'<div class="modal-meta-row">'
            f'<span class="meta-badge">Mô hình: {pred["label"]}</span>'
            f'<span class="meta-badge">Thời gian: {result["elapsed_ms"]:.0f} ms</span>'
            f'<span class="meta-badge">{tier_desc}</span>'
            f"</div>"
        )
    else:
        unique_denoms = {p["denomination"] for p in predictions}
        consensus_badge = (
            f"Đồng thuận: {format_vnd(next(iter(unique_denoms)))}"
            if len(unique_denoms) == 1
            else "Các mô hình cho kết quả khác nhau"
        )
        cards_html = "".join(
            f'<div class="model-pred-card">'
            f'<div class="model-pred-name">{html.escape(p["label"])}</div>'
            f'<div class="model-pred-denom">{format_vnd(p["denomination"])}</div>'
            f'<div class="model-pred-time">Thời gian: {p["elapsed_ms"]:.0f} ms</div>'
            f"</div>"
            for p in predictions
        )
        banner_body = (
            f'<div class="modal-result-label">Kết quả đối chiếu {len(predictions)} mô hình</div>'
            f'<div class="modal-meta-row" style="margin-top:0.2rem;">'
            f'<span class="meta-badge">{consensus_badge}</span>'
            f'<span class="meta-badge">Tổng thời gian: {result["elapsed_ms"]:.0f} ms</span>'
            f'<span class="meta-badge">{tier_desc}</span>'
            f"</div>"
            f'<div class="multi-results-grid">{cards_html}</div>'
        )

    st.markdown(f'<div class="modal-hero-result">{banner_body}</div>', unsafe_allow_html=True)

    improvement = result["improvement"]
    if improvement is not None:
        reason = improvement.get("reason")
        msg = f"{improvement.get('label', '')}" + (f" — {reason}" if reason else "")
        (st.success if improvement.get("is_authentic", True) else st.error)(msg)

    st.session_state.setdefault("show_intermediate", True)
    show_intermediate = st.checkbox(
        "Hiển thị 5 bước xử lý trung gian",
        key="show_intermediate",
    )

    if show_intermediate:
        render_intermediate_gallery(result)
    else:
        st.markdown(
            "<style>div[data-testid='stDialog'] div[role='dialog']{"
            "min-height:auto!important;padding-bottom:1.5rem!important;"
            "}</style>",
            unsafe_allow_html=True,
        )


def render_input_widget(input_mode: str, reset_counter: int) -> Tuple[Optional[np.ndarray], str]:
    """Render the active input widget inside the right workspace and return (BGR, name)."""
    if input_mode == "Tải ảnh":
        uploaded = st.file_uploader(
            INPUT_HINTS["Tải ảnh"],
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key=f"uploader_{reset_counter}",
            label_visibility="collapsed",
        )
        if uploaded is None:
            return None, ""
        bgr = decode_image_bytes(uploaded.getvalue())
        if bgr is None:
            st.error("⚠️ Lỗi đọc ảnh: Không thể giải mã file đã tải lên. Vui lòng thử ảnh khác.")
        return bgr, uploaded.name

    if input_mode == "Webcam":
        captured = st.camera_input(
            INPUT_HINTS["Webcam"],
            key=f"camera_{reset_counter}",
            label_visibility="collapsed",
        )
        if captured is None:
            return None, ""
        bgr = decode_image_bytes(captured.getvalue())
        if bgr is None:
            st.error("⚠️ Lỗi Webcam: Không thể đọc khung hình vừa chụp.")
        return bgr, "webcam_capture.jpg"

    uploaded_vid = st.file_uploader(
        INPUT_HINTS["Video"],
        type=["mp4", "avi", "mov", "mkv"],
        key=f"video_{reset_counter}",
        label_visibility="collapsed",
    )
    if uploaded_vid is None:
        return None, ""

    frame_ratio = st.slider(
        "Chọn vị trí khung hình trong video",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        key=f"video_slider_{reset_counter}",
    )
    ext = Path(uploaded_vid.name).suffix or ".mp4"
    frame_bgr, total_frames, fps = read_video_frame(uploaded_vid.getvalue(), ext, frame_ratio)
    if frame_bgr is None:
        st.error("⚠️ Lỗi đọc Video: Không thể trích xuất khung hình từ video này.")
        return None, ""

    st.caption(
        f"🎞️ Đã trích xuất khung hình từ `{uploaded_vid.name}` (tổng {total_frames} khung, {fps:.1f} FPS)."
    )
    return frame_bgr, uploaded_vid.name


def render_left_rail() -> List[str]:
    """Render branding and multi-select model checkboxes in the left rail."""
    selected_models: List[str] = []
    with st.container(key="left_rail", border=False):
        render_top_left_logo()
        st.markdown('<h1 class="app-title-left">VND SCANNER</h1>', unsafe_allow_html=True)

        with st.container(key="rail_model_card", border=True):
            st.markdown('<div class="rail-card-title">MÔ HÌNH NHẬN DẠNG</div>', unsafe_allow_html=True)
            for model_name in MODEL_NAMES:
                checked = st.checkbox(
                    MODEL_LABELS.get(model_name, model_name),
                    value=(model_name == "svm_hog_hsv"),
                    key=f"model_chk_{model_name}",
                    width="stretch",
                )
                if checked:
                    selected_models.append(model_name)

        inject_custom_styles()
    return selected_models


def render_preview(input_bgr: np.ndarray, source_name: str) -> None:
    """Compact the dropzone and show a height-capped preview for image/video inputs."""
    st.markdown(
        "<style>[data-testid='stFileUploaderDropzone']{"
        "min-height:92px!important;padding:0.85rem 1.2rem!important;flex-direction:row!important;"
        "}</style>",
        unsafe_allow_html=True,
    )
    preview_uri = encode_image_data_uri(input_bgr)
    if preview_uri:
        safe_name = html.escape(source_name)
        st.markdown(
            f'<div class="preview-box"><img src="{preview_uri}" alt="{safe_name}" />'
            f'<div class="preview-caption">Xem trước đầu vào: {safe_name}</div></div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    """Entry point for the Streamlit Vietnamese currency recognition demo."""
    st.set_page_config(
        page_title="VND SCANNER",
        page_icon="💵",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    col_left, col_right = st.columns([0.92, 2.78], gap=None)
    with col_left:
        selected_models = render_left_rail()

    with col_right:
        with st.container(key="right_workspace", border=False):
            st.session_state.setdefault("input_mode", INPUT_MODES[0])
            st.session_state.setdefault("reset_counter", 0)

            _, mode_center, _ = st.columns([0.95, 2.1, 0.95])
            with mode_center:
                selected_mode = st.segmented_control(
                    "Phương thức nạp ảnh",
                    options=INPUT_MODES,
                    default=st.session_state["input_mode"],
                    required=True,
                    format_func=lambda m: INPUT_MODE_ICONS[m],
                    label_visibility="collapsed",
                    width="stretch",
                )
            if selected_mode != st.session_state["input_mode"]:
                st.session_state["input_mode"] = selected_mode
                st.rerun()

            hint_col, refresh_col = st.columns([11.3, 0.7], gap="small", vertical_alignment="center")
            with hint_col:
                st.markdown(
                    f'<div class="upload-hint-text">{INPUT_HINTS[st.session_state["input_mode"]]}</div>',
                    unsafe_allow_html=True,
                )
            with refresh_col:
                if st.button("", icon=":material/refresh:", key="refresh_btn", help="Làm mới trang & xóa dữ liệu đang nạp"):
                    st.session_state.pop("last_image_sig", None)
                    st.session_state.pop("last_result", None)
                    st.session_state["reset_counter"] += 1
                    st.rerun()

            input_bgr, source_name = render_input_widget(
                st.session_state["input_mode"], st.session_state["reset_counter"]
            )
            if input_bgr is not None and st.session_state["input_mode"] != "Webcam":
                render_preview(input_bgr, source_name)

            st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
            _, btn_left, btn_right, _ = st.columns([2.2, 0.95, 0.95, 2.2], gap="small")
            with btn_left:
                reopen_clicked = st.button(
                    "Kết quả",
                    icon=":material/assignment:",
                    type="secondary",
                    width="stretch",
                    disabled="last_result" not in st.session_state,
                )
            with btn_right:
                run_clicked = st.button(
                    "Nhận dạng", icon=":material/document_scanner:", type="primary", width="stretch"
                )

            if input_bgr is None:
                if run_clicked:
                    st.warning("⚠️ Chưa có dữ liệu đầu vào: Vui lòng tải ảnh, chụp bằng Webcam hoặc nạp Video trước khi nhấn Nhận dạng.")
                elif reopen_clicked and "last_result" in st.session_state:
                    show_result_dialog(st.session_state["last_result"])
                return

            image_sig = compute_image_signature(input_bgr, source_name)
            is_new_image = image_sig != st.session_state.get("last_image_sig")

            if run_clicked or is_new_image:
                if not selected_models:
                    st.warning("⚠️ Chưa chọn mô hình: Vui lòng tích ít nhất 1 mô hình ở cột bên trái.")
                else:
                    try:
                        with st.spinner(f"Đang phân tích `{source_name}` bằng {len(selected_models)} mô hình..."):
                            result = run_multi_model_pipeline(input_bgr, selected_models)
                        st.session_state["last_image_sig"] = image_sig
                        st.session_state["last_result"] = result
                        show_result_dialog(result)
                    except FileNotFoundError as exc:
                        st.error(f"⚠️ Thiếu mô hình: {exc}")
                    except Exception as exc:
                        st.error(f"⚠️ Đã xảy ra lỗi khi xử lý ảnh: {exc}")
            elif reopen_clicked and "last_result" in st.session_state:
                show_result_dialog(st.session_state["last_result"])


if __name__ == "__main__":
    main()
