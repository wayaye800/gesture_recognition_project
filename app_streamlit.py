# app_streamlit.py
import streamlit as st
import cv2
import numpy as np
import torch
import mediapipe as mp
import os
from models import ModelA
from models import ModelB
from models import ModelC
import time

# --- 页面配置 ---
st.set_page_config(page_title="手势数字识别 (0-9)", layout="centered")
st.title("✋ 实时手势数字识别 (0-9)")
st.markdown("将你的手放在摄像头前，系统将自动识别并显示数字。")

# --- 侧边栏模型选择 ---
model_choice = st.sidebar.selectbox("选择模型 (Model)", options=['A', 'B', 'C'], index=1)
start_button = st.sidebar.button("启动摄像头识别", type="primary")
stop_button = st.sidebar.button("停止摄像头识别")


# --- 模型加载（缓存）---
@st.cache_resource
def load_model(model_choice):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_map = {'A': ModelA, 'B': ModelB, 'C': ModelC}
    model = model_map[model_choice](num_classes=10).to(device)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "outputs", "models", f"model_{model_choice}_best.pth")
    if not os.path.exists(model_path):
        st.error(f"模型文件不存在：{model_path}")
        st.stop()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device


# --- 全局控制变量 ---
if 'running' not in st.session_state:
    st.session_state.running = False
if 'placeholder' not in st.session_state:
    st.session_state.placeholder = None

# --- 启动 / 停止逻辑 ---
if start_button:
    st.session_state.running = True
if stop_button:
    st.session_state.running = False

# --- 实时视频处理（使用 OpenCV）---
if st.session_state.running:
    # 加载模型
    model, device = load_model(model_choice)
    # 初始化 MediaPipe
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("无法打开摄像头")
        st.stop()
    # 显示视频的占位符
    frame_placeholder = st.empty()
    st.warning("识别进行中... 点击「停止摄像头识别」结束。")

    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            break
        # 水平镜像
        frame = cv2.flip(frame, 1)
        # 转换为 RGB 供 MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                h, w, _ = frame.shape
                x_min = int(min([lm.x for lm in hand_landmarks.landmark]) * w) - 20
                x_max = int(max([lm.x for lm in hand_landmarks.landmark]) * w) + 20
                y_min = int(min([lm.y for lm in hand_landmarks.landmark]) * h) - 20
                y_max = int(max([lm.y for lm in hand_landmarks.landmark]) * h) + 20
                x_min, x_max = max(0, x_min), min(w, x_max)
                y_min, y_max = max(0, y_min), min(h, y_max)
                hand_roi = frame[y_min:y_max, x_min:x_max]
                if hand_roi.size != 0:
                    gray = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)
                    gray = cv2.resize(gray, (100, 100))
                    gray = gray.astype(np.float32) / 255.0
                    input_tensor = torch.tensor(gray, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                    with torch.no_grad():
                        output = model(input_tensor)
                        pred = torch.argmax(output, dim=1).item()
                    gesture = str(pred)
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                    cv2.putText(frame, gesture, (x_min, y_min - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
        # 将 BGR 转为 RGB 以便在 Streamlit 中显示
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
        # 控制帧率，避免 CPU 占用过高
        time.sleep(0.03)  # 约 30 FPS
    cap.release()
    st.session_state.running = False
    st.rerun()
else:
    st.info("点击侧边栏的「启动摄像头识别」按钮开始。")