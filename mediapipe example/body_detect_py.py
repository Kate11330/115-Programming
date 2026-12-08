from pathlib import Path
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
MODEL_PATH = Path.home() / ".cache" / "mediapipe" / "pose_landmarker_full.task"

# MediaPipe Pose 的 33 個 landmark 連線：臉部、軀幹、手臂與腿部。
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]


st.set_page_config(page_title="MediaPipe 人體骨架偵測", page_icon="🧍", layout="wide")
st.title("MediaPipe 人體骨架偵測")
st.write("載入一張含有人物的圖片，並在右側預覽圖上疊加人體骨架。")

uploaded_file = st.file_uploader(
    "載入圖片",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=False,
    help="按下瀏覽按鈕會開啟檔案選擇對話方塊。",
)


@st.cache_resource(show_spinner=False)
def get_pose_model_path() -> str:
    """下載並快取 MediaPipe Pose Landmarker 模型。"""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size == 0:
        temporary_path = MODEL_PATH.with_suffix(".task.tmp")
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=90) as response:
                temporary_path.write_bytes(response.read())
            temporary_path.replace(MODEL_PATH)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
    return str(MODEL_PATH)


def draw_pose(image_rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """使用 MediaPipe Tasks 偵測姿勢，回傳疊有骨架的 RGB 圖片及偵測結果。"""
    model_path = get_pose_model_path()
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=5,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    height, width = image_rgb.shape[:2]
    output = image_rgb.copy()
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    found_pose = bool(result.pose_landmarks)
    for landmarks in result.pose_landmarks:
        points = []
        for landmark in landmarks:
            if float(landmark.visibility) < 0.35:
                points.append(None)
                continue
            x = int(np.clip(round(landmark.x * width), 0, width - 1))
            y = int(np.clip(round(landmark.y * height), 0, height - 1))
            points.append((x, y))

        for start, end in POSE_CONNECTIONS:
            if points[start] is not None and points[end] is not None:
                cv2.line(
                    output, points[start], points[end],
                    color=(40, 220, 80), thickness=3, lineType=cv2.LINE_AA,
                )

        for point in points:
            if point is not None:
                cv2.circle(
                    output, point, radius=4,
                    color=(255, 90, 60), thickness=-1, lineType=cv2.LINE_AA,
                )

    return output, found_pose


st.divider()
left_column, right_column = st.columns(2, gap="large")

if uploaded_file is None:
    with left_column:
        st.subheader("原始圖片")
        st.info("請先按上方的「載入圖片」選擇圖片。")
    with right_column:
        st.subheader("人體骨架偵測結果")
        st.info("選取圖片後，偵測結果會顯示在這裡。")
else:
    try:
        original_image = Image.open(uploaded_file).convert("RGB")
        image_rgb = np.array(original_image)
    except Exception as error:
        st.error(f"無法讀取圖片：{error}")
    else:
        with st.spinner("正在下載模型並偵測人體骨架…"):
            try:
                annotated_image, found_pose = draw_pose(image_rgb)
                detection_error = None
            except Exception as error:
                annotated_image = image_rgb
                found_pose = False
                detection_error = str(error)

        with left_column:
            st.subheader("原始圖片")
            st.image(original_image, use_container_width=True)

        with right_column:
            st.subheader("人體骨架偵測結果")
            st.image(annotated_image, use_container_width=True)
            if detection_error:
                st.error(f"人體骨架偵測失敗：{detection_error}")
            elif not found_pose:
                st.warning("圖片中沒有偵測到人體；右側顯示原始圖片。")
