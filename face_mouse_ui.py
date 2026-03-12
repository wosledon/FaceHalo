#!/usr/bin/env python3
"""
面部鼠标控制器 - PyQt6 UI 版本
支持黑色/白色幕布模式，只显示面部骨骼
"""

import sys
import os
import cv2
import numpy as np
import pyautogui
import time
import math
import urllib.request
from collections import deque
from enum import Enum, auto
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Tuple

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QSlider, QCheckBox, QGroupBox,
    QGridLayout, QFrame, QSplitter, QTextEdit, QSpinBox, QDoubleSpinBox,
    QTabWidget, QStatusBar, QMenuBar, QMenu, QFileDialog, QMessageBox,
    QSizePolicy
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QSize, QMutex, QRect
from PyQt6.QtGui import QImage, QPixmap, QFont, QIcon, QColor, QPainter, QPen, QFontMetrics

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions


# 配置 pyautogui
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01


class MouseAction(Enum):
    """鼠标动作枚举"""
    NONE = auto()
    LEFT_CLICK = auto()
    RIGHT_CLICK = auto()
    DOUBLE_CLICK = auto()
    SCROLL_UP = auto()
    SCROLL_DOWN = auto()
    DRAG_START = auto()
    DRAG_END = auto()


@dataclass
class ActionBinding:
    """动作绑定配置"""
    name: str
    description: str
    trigger: str
    icon: str
    color: Tuple[int, int, int]
    enabled: bool = True  # 是否绑定鼠标操作


# 预定义的动作绑定
# 只保留张嘴双击绑定鼠标，其他动作仅展示不绑定
ACTION_BINDINGS = {
    MouseAction.LEFT_CLICK: ActionBinding(
        name="眨眼",
        description="检测到眨眼动作",
        trigger="眨眼 (EAR < 0.2, 3帧)",
        icon="👁️",
        color=(0, 255, 0),
        enabled=False  # 仅展示，不绑定
    ),
    MouseAction.RIGHT_CLICK: ActionBinding(
        name="长闭眼睛",
        description="检测到长时间闭眼",
        trigger="闭眼 0.5秒 (15帧)",
        icon="👁️",
        color=(255, 165, 0),
        enabled=False  # 仅展示，不绑定
    ),
    MouseAction.DOUBLE_CLICK: ActionBinding(
        name="双击",
        description="快速张嘴触发双击",
        trigger="张嘴 (Ratio > 0.3, 3帧)",
        icon="🖱️",
        color=(0, 191, 255),
        enabled=True  # 绑定双击
    ),
    MouseAction.DRAG_START: ActionBinding(
        name="长张嘴",
        description="检测到长时间张嘴",
        trigger="张嘴 0.6秒 (20帧)",
        icon="👄",
        color=(255, 0, 255),
        enabled=False  # 仅展示，不绑定
    ),
    MouseAction.DRAG_END: ActionBinding(
        name="结束拖拽",
        description="再次长时间张嘴结束拖拽",
        trigger="张嘴 0.6秒 (20帧)",
        icon="✋",
        color=(255, 0, 0),
        enabled=True  # 绑定拖拽结束
    ),
}


class CameraThread(QThread):
    """摄像头处理线程"""
    frame_ready = pyqtSignal(np.ndarray, object, MouseAction, float, float)
    landmarks_ready = pyqtSignal(list)
    mouse_moved = pyqtSignal(int, int)
    action_triggered = pyqtSignal(MouseAction)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.mutex = QMutex()
        self.running = False
        self.paused = False
        
        # 设置
        self.show_landmarks = True
        self.background_mode = "black"  # black, white, camera
        self.sensitivity_x = 1.5
        self.sensitivity_y = 1.5
        self.dead_zone = 0.15
        self.mirror_mode = True
        
        # MediaPipe
        self.detector = None
        self.frame_count = 0
        
        # 状态
        self.calibration_data = {'center_x': 0.5, 'center_y': 0.5}
        self.position_history = deque(maxlen=5)
        self.last_action_time = 0
        self.action_cooldown = 0.8
        self.eye_closed_frames = 0
        self.mouth_open_frames = 0
        self.is_dragging = False
        self.screen_width, self.screen_height = pyautogui.size()
        
        # 关键点索引
        self.LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
        self.MOUTH_INDICES = [13, 14, 78, 308, 87, 317, 61, 291]
        self.NOSE_TIP = 1
        self.CHIN = 152
        self.LEFT_CHEEK = 234
        self.RIGHT_CHEEK = 454
        
    def init_detector(self):
        """初始化检测器"""
        model_path = self._get_model_path()
        base_options = BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            running_mode=vision.RunningMode.VIDEO,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        
    def _get_model_path(self):
        """获取模型路径"""
        model_dir = Path(__file__).parent / "models"
        model_dir.mkdir(exist_ok=True)
        model_path = model_dir / "face_landmarker.task"
        
        if not model_path.exists():
            print("Downloading face landmark model...")
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            urllib.request.urlretrieve(url, model_path)
        
        return str(model_path)
    
    def calculate_eye_aspect_ratio(self, landmarks, eye_indices):
        """计算眼睛纵横比"""
        points = [landmarks[i] for i in eye_indices]
        v1 = math.dist((points[1].x, points[1].y), (points[5].x, points[5].y))
        v2 = math.dist((points[2].x, points[2].y), (points[4].x, points[4].y))
        h = math.dist((points[0].x, points[0].y), (points[3].x, points[3].y))
        return (v1 + v2) / (2.0 * h) if h > 0 else 0
    
    def calculate_mouth_open_ratio(self, landmarks):
        """计算嘴巴张开程度"""
        top_lip = landmarks[13]
        bottom_lip = landmarks[14]
        mouth_height = math.dist((top_lip.x, top_lip.y), (bottom_lip.x, bottom_lip.y))
        left_corner = landmarks[78]
        right_corner = landmarks[308]
        mouth_width = math.dist((left_corner.x, left_corner.y), (right_corner.x, right_corner.y))
        return mouth_height / mouth_width if mouth_width > 0 else 0
    
    def detect_head_pose(self, landmarks):
        """检测头部姿态"""
        nose = landmarks[self.NOSE_TIP]
        
        # 使用 mutex 保护读取校准数据
        self.mutex.lock()
        try:
            center_x = self.calibration_data['center_x']
            center_y = self.calibration_data['center_y']
            sensitivity_x = self.sensitivity_x
            sensitivity_y = self.sensitivity_y
            dead_zone = self.dead_zone
        finally:
            self.mutex.unlock()
        
        offset_x = (nose.x - center_x) * sensitivity_x
        offset_y = (nose.y - center_y) * sensitivity_y
        
        # 应用死区
        if abs(offset_x) < dead_zone:
            offset_x = 0
        else:
            offset_x = (offset_x - dead_zone * (1 if offset_x > 0 else -1)) / (1 - dead_zone)
        
        if abs(offset_y) < dead_zone:
            offset_y = 0
        else:
            offset_y = (offset_y - dead_zone * (1 if offset_y > 0 else -1)) / (1 - dead_zone)
        
        offset_x = max(-1, min(1, offset_x))
        offset_y = max(-1, min(1, offset_y))
        
        return offset_x, offset_y, nose.x, nose.y
    
    def smooth_position(self, x, y):
        """平滑鼠标位置"""
        self.position_history.append((x, y))
        if len(self.position_history) < 2:
            return x, y
        avg_x = sum(p[0] for p in self.position_history) / len(self.position_history)
        avg_y = sum(p[1] for p in self.position_history) / len(self.position_history)
        return avg_x, avg_y
    
    def detect_actions(self, landmarks):
        """检测面部动作"""
        current_time = time.time()
        if current_time - self.last_action_time < self.action_cooldown:
            return MouseAction.NONE, 0, 0
        
        left_ear = self.calculate_eye_aspect_ratio(landmarks, self.LEFT_EYE_INDICES)
        right_ear = self.calculate_eye_aspect_ratio(landmarks, self.RIGHT_EYE_INDICES)
        avg_ear = (left_ear + right_ear) / 2
        
        mouth_ratio = self.calculate_mouth_open_ratio(landmarks)
        
        action = MouseAction.NONE
        
        # 眨眼检测
        if avg_ear < 0.2:
            self.eye_closed_frames += 1
        else:
            if self.eye_closed_frames >= 3:
                action = MouseAction.LEFT_CLICK
                self.last_action_time = current_time
            self.eye_closed_frames = 0
        
        # 长时间闭眼 -> 右键
        if self.eye_closed_frames >= 15:
            action = MouseAction.RIGHT_CLICK
            self.last_action_time = current_time
            self.eye_closed_frames = 0
        
        # 张嘴检测
        if mouth_ratio > 0.3:
            self.mouth_open_frames += 1
        else:
            if self.mouth_open_frames >= 3:
                action = MouseAction.DOUBLE_CLICK
                self.last_action_time = current_time
            self.mouth_open_frames = 0
        
        # 长时间张嘴 -> 拖拽
        if self.mouth_open_frames >= 20:
            if self.is_dragging:
                action = MouseAction.DRAG_END
            else:
                action = MouseAction.DRAG_START
            self.last_action_time = current_time
            self.mouth_open_frames = 0
        
        return action, avg_ear, mouth_ratio
    
    def execute_action(self, action):
        """执行鼠标动作 - 只执行启用的绑定"""
        binding = ACTION_BINDINGS.get(action)
        
        # 只执行启用的动作绑定
        if binding and binding.enabled:
            if action == MouseAction.LEFT_CLICK:
                pyautogui.click()
            elif action == MouseAction.RIGHT_CLICK:
                pyautogui.rightClick()
            elif action == MouseAction.DOUBLE_CLICK:
                pyautogui.doubleClick()
            elif action == MouseAction.DRAG_START:
                self.is_dragging = True
                pyautogui.mouseDown()
            elif action == MouseAction.DRAG_END:
                self.is_dragging = False
                pyautogui.mouseUp()
        
        # 所有检测到的动作都发送信号用于展示（包括未启用的）
        if action != MouseAction.NONE:
            self.action_triggered.emit(action)
    
    def draw_skeleton(self, image, landmarks, color=(0, 255, 0), scale_to_size=None):
        """绘制面部骨骼"""
        h, w = image.shape[:2]
        
        # 定义连接关系
        connections = [
            # 脸部轮廓
            [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
            # 左眉
            [336, 296, 334, 293, 300, 285, 295],
            # 右眉
            [70, 63, 105, 66, 107, 55, 65],
            # 鼻梁
            [6, 197, 195, 5, 4, 1, 19, 94, 2],
            # 左眼
            [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33],
            # 右眼
            [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382, 362],
            # 上嘴唇
            [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78],
            # 下嘴唇
            [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78],
        ]
        
        # 绘制线条
        for connection in connections:
            for i in range(len(connection) - 1):
                idx1, idx2 = connection[i], connection[i + 1]
                if idx1 < len(landmarks) and idx2 < len(landmarks):
                    pt1 = (int(landmarks[idx1].x * w), int(landmarks[idx1].y * h))
                    pt2 = (int(landmarks[idx2].x * w), int(landmarks[idx2].y * h))
                    cv2.line(image, pt1, pt2, color, 2)
        
        # 绘制关键点
        for idx in [self.NOSE_TIP, self.CHIN, self.LEFT_CHEEK, self.RIGHT_CHEEK]:
            pt = landmarks[idx]
            cv2.circle(image, (int(pt.x * w), int(pt.y * h)), 5, (0, 0, 255), -1)
        
        return image
    
    def run(self):
        """主循环"""
        self.init_detector()
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # 使用DirectShow后端
        
        if not cap.isOpened():
            print("Error: Cannot open camera")
            return
        
        # 设置分辨率
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.running = True
        
        while self.running:
            if self.paused:
                time.sleep(0.1)
                continue
            
            ret, frame = cap.read()
            if not ret:
                continue
            
            if self.mirror_mode:
                frame = cv2.flip(frame, 1)
            
            # 处理帧
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            self.frame_count += 1
            results = self.detector.detect_for_video(mp_image, self.frame_count)
            
            action = MouseAction.NONE
            ear = 0
            mouth_ratio = 0
            landmarks = None
            
            if results and results.face_landmarks:
                landmarks = results.face_landmarks[0]
                
                # 头部姿态
                offset_x, offset_y, nose_x, nose_y = self.detect_head_pose(landmarks)
                
                # 计算屏幕位置
                screen_x = self.screen_width * (0.5 + offset_x * 0.5)
                screen_y = self.screen_height * (0.5 + offset_y * 0.5)
                smooth_x, smooth_y = self.smooth_position(screen_x, screen_y)
                
                # 移动鼠标
                pyautogui.moveTo(smooth_x, smooth_y, duration=0.01)
                self.mouse_moved.emit(int(smooth_x), int(smooth_y))
                
                # 检测动作
                action, ear, mouth_ratio = self.detect_actions(landmarks)
                self.execute_action(action)
                
                # 发送骨骼数据
                self.landmarks_ready.emit(landmarks)
            
            # 创建显示帧
            display_frame = self.create_display_frame(frame, landmarks)
            
            # 发送帧
            self.frame_ready.emit(display_frame, landmarks, action, ear, mouth_ratio)
        
        cap.release()
    
    def create_display_frame(self, camera_frame, landmarks):
        """创建显示帧 - 固定输出 640x480"""
        # 固定输出尺寸
        output_w, output_h = 640, 480
        
        print(f"[DEBUG] create_display_frame: background_mode={self.background_mode}, landmarks={'有' if landmarks else '无'}")
        
        if self.background_mode == "camera":
            # 将摄像头帧缩放到 640x480
            display = cv2.resize(camera_frame, (output_w, output_h), interpolation=cv2.INTER_LINEAR)
        elif self.background_mode == "black":
            display = np.zeros((output_h, output_w, 3), dtype=np.uint8)
        else:  # white
            display = np.ones((output_h, output_w, 3), dtype=np.uint8) * 255
        
        # 绘制骨骼 - 需要缩放关键点坐标
        if landmarks and self.show_landmarks:
            # 根据背景选择颜色
            if self.background_mode == "white":
                skeleton_color = (0, 100, 0)  # 深绿色
            else:
                skeleton_color = (0, 255, 0)  # 亮绿色
            
            display = self.draw_skeleton(display, landmarks, skeleton_color, scale_to_size=(output_w, output_h))
        elif not landmarks and self.background_mode != "camera":
            # 在黑色/白色幕布模式下，如果没有检测到面部，显示提示文字
            text = "No Face Detected"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            thickness = 2
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            text_x = (output_w - text_size[0]) // 2
            text_y = (output_h + text_size[1]) // 2
            
            # 根据背景选择文字颜色
            if self.background_mode == "white":
                text_color = (100, 100, 100)  # 灰色
            else:
                text_color = (200, 200, 200)  # 浅灰色
            
            cv2.putText(display, text, (text_x, text_y), font, font_scale, text_color, thickness)
        
        return display
    
    def stop(self):
        """停止线程"""
        self.running = False
        self.wait()


class ActionDisplayWidget(QWidget):
    """当前动作展示组件"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_action = MouseAction.NONE
        self.action_start_time = 0
        self.init_ui()
        
        # 动画定时器
        self.animation_timer = QTimer(self)
        self.animation_timer.timeout.connect(self.update_animation)
        self.animation_timer.start(50)  # 20fps
        self.pulse_value = 0
    
    def init_ui(self):
        self.setFixedHeight(90)
        self.setMinimumWidth(200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("""
            ActionDisplayWidget {
                background-color: #2d2d2d;
                border-radius: 8px;
                border: 1px solid #3d3d3d;
            }
        """)
    
    def set_action(self, action: MouseAction):
        """设置当前动作"""
        current_time = time.time()
        if action != self.current_action:
            self.current_action = action
            self.action_start_time = current_time
            self.update()
        elif action != MouseAction.NONE:
            # 动作相同但仍在进行中，也更新显示以刷新持续时间
            self.update()
    
    def update_animation(self):
        """更新动画"""
        self.pulse_value = (self.pulse_value + 1) % 20
        if self.current_action != MouseAction.NONE:
            self.update()
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        width = self.width()
        height = self.height()
        
        # 背景
        if self.current_action != MouseAction.NONE:
            binding = ACTION_BINDINGS.get(self.current_action)
            if binding:
                # 脉冲效果
                alpha = 100 + int(50 * abs(self.pulse_value - 10) / 10)
                color = QColor(binding.color[0], binding.color[1], binding.color[2], alpha)
                painter.fillRect(self.rect(), color)
        
        # 文字
        painter.setPen(Qt.GlobalColor.white)
        
        if self.current_action == MouseAction.NONE:
            # 默认状态
            font = QFont("Microsoft YaHei", 11)
            painter.setFont(font)
            text = "等待动作..."
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)
        else:
            binding = ACTION_BINDINGS.get(self.current_action)
            if binding:
                # 动作名称
                font = QFont("Microsoft YaHei", 14, QFont.Weight.Bold)
                painter.setFont(font)
                text = f"{binding.icon} {binding.name}"
                painter.drawText(QRect(0, 8, width, 26), Qt.AlignmentFlag.AlignCenter, text)
                
                # 触发条件
                font = QFont("Microsoft YaHei", 9)
                painter.setFont(font)
                painter.setPen(QColor(200, 200, 200))
                painter.drawText(QRect(0, 36, width, 18), Qt.AlignmentFlag.AlignCenter, binding.trigger)
                
                # 持续时间 - 使用固定宽度格式防止跳动
                duration = time.time() - self.action_start_time
                font = QFont("Microsoft YaHei", 8)
                painter.setFont(font)
                painter.setPen(QColor(150, 150, 150))
                # 使用固定宽度格式，如 "00.0s" 确保文本不会跳动
                duration_text = f"持续时间: {duration:4.1f}s"
                painter.drawText(QRect(0, 56, width, 16), Qt.AlignmentFlag.AlignCenter, duration_text)
        
        painter.end()


class ActionPanel(QWidget):
    """动作绑定面板"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(8, 8, 8, 8)
        
        # 标题
        title = QLabel("🎮 动作绑定")
        title.setFont(QFont("Microsoft YaHei", 12, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color: #ffffff; margin-bottom: 3px;")
        layout.addWidget(title)
        
        # 当前动作展示区域
        self.action_display = ActionDisplayWidget()
        layout.addWidget(self.action_display)
        
        # 分隔线
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("background-color: #4d4d4d; max-height: 1px;")
        layout.addWidget(line)
        
        # 动作列表标题
        list_title = QLabel("📋 所有动作")
        list_title.setFont(QFont("Microsoft YaHei", 11, QFont.Weight.Bold))
        list_title.setStyleSheet("color: #ffffff; margin-top: 3px;")
        layout.addWidget(list_title)
        
        # 动作列表 - 使用 QScrollArea 防止挤压
        from PyQt6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setSpacing(8)
        scroll_layout.setContentsMargins(0, 0, 0, 0)
        
        for action, binding in ACTION_BINDINGS.items():
            card = self.create_action_card(action, binding)
            scroll_layout.addWidget(card)
        
        scroll_layout.addStretch()
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, stretch=1)
    
    def create_action_card(self, action: MouseAction, binding: ActionBinding) -> QFrame:
        """创建动作卡片 - 更紧凑，显示绑定状态"""
        card = QFrame()
        card.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        
        # 绑定的动作使用实线边框，未绑定的使用虚线/半透明
        if binding.enabled:
            border_style = f"border-left: 4px solid rgb({binding.color[0]}, {binding.color[1]}, {binding.color[2]});"
            bg_alpha = "ff"
        else:
            border_style = f"border-left: 4px solid rgba({binding.color[0]}, {binding.color[1]}, {binding.color[2]}, 100);"
            bg_alpha = "80"
        
        card.setStyleSheet(f"""
            QFrame {{
                background-color: #2d2d2d;
                border-radius: 6px;
                {border_style}
            }}
            QFrame:hover {{
                background-color: #3d3d3d;
            }}
        """)
        
        layout = QHBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)
        
        # 图标
        icon_label = QLabel(binding.icon)
        icon_label.setFont(QFont("Segoe UI Emoji", 20))
        layout.addWidget(icon_label)
        
        # 信息
        info_layout = QVBoxLayout()
        info_layout.setSpacing(2)
        
        # 名称 + 绑定状态标识
        name_text = f"<b>{binding.name}</b>"
        if binding.enabled:
            name_text += " <span style='color: #4CAF50; font-size: 8px;'>[已绑定]</span>"
        else:
            name_text += " <span style='color: #888888; font-size: 8px;'>[仅展示]</span>"
        
        name_label = QLabel(name_text)
        name_label.setFont(QFont("Microsoft YaHei", 10))
        name_label.setStyleSheet("color: white;")
        info_layout.addWidget(name_label)
        
        desc_label = QLabel(binding.description)
        desc_label.setFont(QFont("Microsoft YaHei", 9))
        desc_label.setStyleSheet("color: #bbbbbb;")
        desc_label.setWordWrap(True)
        info_layout.addWidget(desc_label)
        
        trigger_label = QLabel(f"触发: {binding.trigger}")
        trigger_label.setFont(QFont("Microsoft YaHei", 8))
        trigger_label.setStyleSheet(f"color: rgb({binding.color[0]}, {binding.color[1]}, {binding.color[2]}); font-weight: bold;")
        info_layout.addWidget(trigger_label)
        
        layout.addLayout(info_layout, stretch=1)
        
        return card
    
    def update_action(self, action: MouseAction):
        """更新当前动作显示 - 每次调用都刷新持续时间"""
        self.action_display.set_action(action)
        # 强制重绘以更新持续时间
        self.action_display.update()


class SettingsPanel(QWidget):
    """设置面板"""
    
    settings_changed = pyqtSignal(dict)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(8, 8, 8, 8)
        
        # 标题
        title = QLabel("⚙️ 设置")
        title.setFont(QFont("Microsoft YaHei", 12, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color: #ffffff; margin-bottom: 3px;")
        layout.addWidget(title)
        
        # 背景模式
        bg_group = QGroupBox("🎨 背景模式")
        bg_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        bg_layout = QVBoxLayout(bg_group)
        bg_layout.setSpacing(5)
        bg_layout.setContentsMargins(8, 12, 8, 8)
        
        self.bg_combo = QComboBox()
        self.bg_combo.addItems(["黑色幕布", "白色幕布", "摄像头画面"])
        self.bg_combo.currentIndexChanged.connect(self.on_bg_changed)
        self.bg_combo.setStyleSheet("""
            QComboBox {
                padding: 4px;
                border-radius: 4px;
                background-color: #3d3d3d;
                font-size: 11px;
            }
            QComboBox:hover {
                background-color: #4d4d4d;
            }
        """)
        bg_layout.addWidget(self.bg_combo)
        
        layout.addWidget(bg_group)
        
        # 灵敏度
        sens_group = QGroupBox("🎯 灵敏度")
        sens_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        sens_layout = QGridLayout(sens_group)
        sens_layout.setSpacing(5)
        sens_layout.setContentsMargins(8, 12, 8, 8)
        
        sens_layout.addWidget(QLabel("X:"), 0, 0)
        self.sens_x_slider = QSlider(Qt.Orientation.Horizontal)
        self.sens_x_slider.setRange(50, 300)
        self.sens_x_slider.setValue(150)
        self.sens_x_slider.valueChanged.connect(self.on_settings_changed)
        sens_layout.addWidget(self.sens_x_slider, 0, 1)
        self.sens_x_label = QLabel("1.5")
        self.sens_x_label.setStyleSheet("color: #4CAF50; font-weight: bold; min-width: 30px;")
        sens_layout.addWidget(self.sens_x_label, 0, 2)
        
        sens_layout.addWidget(QLabel("Y:"), 1, 0)
        self.sens_y_slider = QSlider(Qt.Orientation.Horizontal)
        self.sens_y_slider.setRange(50, 300)
        self.sens_y_slider.setValue(150)
        self.sens_y_slider.valueChanged.connect(self.on_settings_changed)
        sens_layout.addWidget(self.sens_y_slider, 1, 1)
        self.sens_y_label = QLabel("1.5")
        self.sens_y_label.setStyleSheet("color: #4CAF50; font-weight: bold; min-width: 30px;")
        sens_layout.addWidget(self.sens_y_label, 1, 2)
        
        layout.addWidget(sens_group)
        
        # 死区
        dead_group = QGroupBox("🛡️ 死区")
        dead_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        dead_layout = QHBoxLayout(dead_group)
        dead_layout.setSpacing(5)
        dead_layout.setContentsMargins(8, 12, 8, 8)
        
        self.dead_slider = QSlider(Qt.Orientation.Horizontal)
        self.dead_slider.setRange(0, 50)
        self.dead_slider.setValue(15)
        self.dead_slider.valueChanged.connect(self.on_settings_changed)
        dead_layout.addWidget(self.dead_slider)
        
        self.dead_label = QLabel("0.15")
        self.dead_label.setStyleSheet("color: #ff9800; font-weight: bold; min-width: 35px;")
        dead_layout.addWidget(self.dead_label)
        
        layout.addWidget(dead_group)
        
        # 选项
        options_group = QGroupBox("🔧 选项")
        options_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        options_layout = QVBoxLayout(options_group)
        options_layout.setSpacing(5)
        options_layout.setContentsMargins(8, 12, 8, 8)
        
        self.mirror_check = QCheckBox("镜像模式")
        self.mirror_check.setChecked(True)
        self.mirror_check.stateChanged.connect(self.on_settings_changed)
        self.mirror_check.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mirror_check.setStyleSheet("font-size: 11px;")
        options_layout.addWidget(self.mirror_check)
        
        self.landmarks_check = QCheckBox("显示骨骼")
        self.landmarks_check.setChecked(True)
        self.landmarks_check.stateChanged.connect(self.on_settings_changed)
        self.landmarks_check.setCursor(Qt.CursorShape.PointingHandCursor)
        self.landmarks_check.setStyleSheet("font-size: 11px;")
        options_layout.addWidget(self.landmarks_check)
        
        layout.addWidget(options_group)
        
        # 控制按钮 - 更紧凑
        control_group = QGroupBox("🎮 控制")
        control_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        control_layout = QVBoxLayout(control_group)
        control_layout.setSpacing(6)
        control_layout.setContentsMargins(8, 12, 8, 8)
        
        self.calibrate_btn = QPushButton("📍 校准")
        self.calibrate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.calibrate_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                padding: 8px;
                font-size: 11px;
                font-weight: bold;
                border-radius: 4px;
                border: none;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QPushButton:pressed {
                background-color: #0D47A1;
            }
        """)
        control_layout.addWidget(self.calibrate_btn)
        
        self.pause_btn = QPushButton("⏸️ 暂停")
        self.pause_btn.setCheckable(True)
        self.pause_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pause_btn.setStyleSheet("""
            QPushButton {
                background-color: #ff9800;
                color: white;
                padding: 8px;
                font-size: 11px;
                font-weight: bold;
                border-radius: 4px;
                border: none;
            }
            QPushButton:hover {
                background-color: #f57c00;
            }
            QPushButton:pressed {
                background-color: #e65100;
            }
            QPushButton:checked {
                background-color: #f44336;
            }
            QPushButton:checked:hover {
                background-color: #d32f2f;
            }
        """)
        control_layout.addWidget(self.pause_btn)
        
        layout.addWidget(control_group)
    
    def on_bg_changed(self, index):
        """背景模式改变"""
        modes = ["black", "white", "camera"]
        selected_mode = modes[index]
        print(f"[DEBUG] 背景模式改变: index={index}, mode={selected_mode}")
        self.settings_changed.emit({"background_mode": selected_mode})
    
    def on_settings_changed(self):
        """设置改变"""
        self.sens_x_label.setText(f"{self.sens_x_slider.value() / 100:.1f}")
        self.sens_y_label.setText(f"{self.sens_y_slider.value() / 100:.1f}")
        self.dead_label.setText(f"{self.dead_slider.value() / 100:.2f}")
        
        self.settings_changed.emit({
            "sensitivity_x": self.sens_x_slider.value() / 100,
            "sensitivity_y": self.sens_y_slider.value() / 100,
            "dead_zone": self.dead_slider.value() / 100,
            "mirror_mode": self.mirror_check.isChecked(),
            "show_landmarks": self.landmarks_check.isChecked(),
        })


class MainWindow(QMainWindow):
    """主窗口"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("面部鼠标控制器")
        self.setMinimumSize(900, 600)
        self.resize(1200, 700)
        
        # 设置深色主题
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
            QWidget {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            QGroupBox {
                border: 1px solid #3d3d3d;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QComboBox, QSlider {
                background-color: #3d3d3d;
                border-radius: 3px;
                padding: 5px;
            }
            QCheckBox {
                spacing: 8px;
            }
            QLabel {
                color: #ffffff;
            }
        """)
        
        self.camera_thread = None
        self.current_landmarks = None
        
        self.init_ui()
        self.init_camera()
    
    def init_ui(self):
        """初始化UI"""
        central = QWidget()
        self.setCentralWidget(central)
        
        layout = QHBoxLayout(central)
        layout.setSpacing(15)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # 左侧面板 - 视频显示
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        # 视频标签 - 使用相对尺寸，保持宽高比
        video_container = QFrame()
        video_container.setStyleSheet("""
            QFrame {
                background-color: #0a0a0a;
                border: 2px solid #4d4d4d;
                border-radius: 8px;
            }
        """)
        video_container.setMinimumSize(480, 360)
        video_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        
        video_layout = QVBoxLayout(video_container)
        video_layout.setContentsMargins(4, 4, 4, 4)
        
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setText("🎥 点击\"开始\"启动摄像头")
        self.video_label.setStyleSheet("""
            QLabel {
                color: #888888;
                font-size: 16px;
                font-weight: bold;
                background-color: #0a0a0a;
                border-radius: 4px;
            }
        """)
        self.video_label.setMinimumSize(320, 240)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        video_layout.addWidget(self.video_label)
        
        left_layout.addWidget(video_container, stretch=1)
        
        # 底部控制栏 - 状态 + 按钮
        bottom_bar = QHBoxLayout()
        bottom_bar.setSpacing(10)
        
        # 状态栏
        self.status_mouse = QLabel("🖱️ 鼠标: 未启动")
        self.status_face = QLabel("😊 面部: 未检测")
        self.status_action = QLabel("⚡ 动作: 无")
        
        for label in [self.status_mouse, self.status_face, self.status_action]:
            label.setFont(QFont("Microsoft YaHei", 10))
            label.setStyleSheet("color: #ffffff; padding: 5px 10px; background-color: #2d2d2d; border-radius: 4px;")
        
        # 动作标签设置固定宽度防止跳动
        self.status_action.setMinimumWidth(200)
        self.status_action.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        
        bottom_bar.addWidget(self.status_mouse)
        bottom_bar.addWidget(self.status_face)
        bottom_bar.addWidget(self.status_action)
        bottom_bar.addStretch()
        
        # 开始/停止按钮 - 更紧凑
        self.start_btn = QPushButton("▶️ 开始")
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                padding: 10px 30px;
                font-size: 13px;
                font-weight: bold;
                border-radius: 6px;
                border: none;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
            QPushButton:disabled {
                background-color: #666666;
                color: #aaaaaa;
            }
        """)
        self.start_btn.clicked.connect(self.start_camera)
        bottom_bar.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("⏹️ 停止")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                padding: 10px 30px;
                font-size: 13px;
                font-weight: bold;
                border-radius: 6px;
                border: none;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #da190b;
            }
            QPushButton:pressed {
                background-color: #b71c1c;
            }
            QPushButton:disabled {
                background-color: #666666;
                color: #aaaaaa;
            }
        """)
        self.stop_btn.clicked.connect(self.stop_camera)
        bottom_bar.addWidget(self.stop_btn)
        
        left_layout.addLayout(bottom_bar)
        
        layout.addWidget(left_panel, stretch=3)
        
        # 右侧面板 - 使用 QSplitter 让用户可以调整大小
        right_panel = QWidget()
        right_panel.setMinimumWidth(320)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(10)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        # 动作面板
        self.action_panel = ActionPanel()
        self.action_panel.setMinimumHeight(300)
        right_layout.addWidget(self.action_panel, stretch=2)
        
        # 设置面板
        self.settings_panel = SettingsPanel()
        self.settings_panel.settings_changed.connect(self.on_settings_changed)
        self.settings_panel.calibrate_btn.clicked.connect(self.calibrate)
        self.settings_panel.pause_btn.clicked.connect(self.toggle_pause)
        right_layout.addWidget(self.settings_panel, stretch=1)
        
        layout.addWidget(right_panel, stretch=2)
        
        # 状态栏
        self.statusBar().showMessage("就绪 - 点击\"开始\"启动")
    
    def init_camera(self):
        """初始化摄像头线程"""
        self.camera_thread = CameraThread(self)
        self.camera_thread.frame_ready.connect(self.on_frame_ready)
        self.camera_thread.mouse_moved.connect(self.on_mouse_moved)
        self.camera_thread.action_triggered.connect(self.on_action_triggered)
        
        # 创建定时器用于实时更新动作持续时间
        self.ui_update_timer = QTimer(self)
        self.ui_update_timer.timeout.connect(self.update_action_duration)
        self.ui_update_timer.start(100)  # 100ms 更新一次
    
    def start_camera(self):
        """开始摄像头"""
        if self.camera_thread and not self.camera_thread.isRunning():
            # 如果线程已完成，重新创建
            if self.camera_thread.isFinished():
                self.camera_thread = CameraThread(self)
                self.camera_thread.frame_ready.connect(self.on_frame_ready)
                self.camera_thread.mouse_moved.connect(self.on_mouse_moved)
                self.camera_thread.action_triggered.connect(self.on_action_triggered)
                # 同步当前 UI 设置到新的线程
                self.sync_settings_to_thread()
            
            self.camera_thread.start()
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.statusBar().showMessage("运行中")
    
    def stop_camera(self):
        """停止摄像头"""
        if self.camera_thread and self.camera_thread.isRunning():
            self.camera_thread.stop()
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            # 重置暂停按钮状态
            self.settings_panel.pause_btn.setChecked(False)
            self.settings_panel.pause_btn.setText("⏸️ 暂停")
            # 清空视频显示
            self.video_label.setPixmap(QPixmap())
            self.video_label.setText("点击\"开始\"启动摄像头")
            self.video_label.setStyleSheet("color: #888888; font-size: 16px;")
            # 重置状态
            self.status_mouse.setText("🖱️ 鼠标: 未启动")
            self.status_face.setText("😊 面部: 未检测")
            self.status_face.setStyleSheet("")
            self.status_action.setText("⚡ 动作: 无")
            self.status_action.setStyleSheet("")
            self.statusBar().showMessage("已停止")
    
    def toggle_pause(self, checked):
        """暂停/继续"""
        if not self.camera_thread:
            return
            
        paused = checked
        self.camera_thread.mutex.lock()
        try:
            self.camera_thread.paused = paused
        finally:
            self.camera_thread.mutex.unlock()
            
        self.settings_panel.pause_btn.setText("▶️ 继续" if paused else "⏸️ 暂停")
        self.statusBar().showMessage("已暂停" if paused else "运行中")
    
    def calibrate(self):
        """校准"""
        if self.camera_thread and self.camera_thread.isRunning() and self.current_landmarks:
            nose = self.current_landmarks[1]  # NOSE_TIP
            # 使用 mutex 保护共享数据
            self.camera_thread.mutex.lock()
            try:
                self.camera_thread.calibration_data['center_x'] = nose.x
                self.camera_thread.calibration_data['center_y'] = nose.y
            finally:
                self.camera_thread.mutex.unlock()
            self.statusBar().showMessage(f"校准完成: ({nose.x:.3f}, {nose.y:.3f})", 3000)
        else:
            self.statusBar().showMessage("请先启动摄像头并确保面部被检测到", 3000)
    
    def on_settings_changed(self, settings):
        """设置改变 - 使用 mutex 保护共享数据"""
        if not self.camera_thread:
            print("[DEBUG] camera_thread 为 None，跳过设置更新")
            return
            
        self.camera_thread.mutex.lock()
        try:
            if "background_mode" in settings:
                old_mode = self.camera_thread.background_mode
                self.camera_thread.background_mode = settings["background_mode"]
                print(f"[DEBUG] 更新 background_mode: {old_mode} -> {settings['background_mode']}")
            if "sensitivity_x" in settings:
                self.camera_thread.sensitivity_x = settings["sensitivity_x"]
            if "sensitivity_y" in settings:
                self.camera_thread.sensitivity_y = settings["sensitivity_y"]
            if "dead_zone" in settings:
                self.camera_thread.dead_zone = settings["dead_zone"]
            if "mirror_mode" in settings:
                self.camera_thread.mirror_mode = settings["mirror_mode"]
            if "show_landmarks" in settings:
                self.camera_thread.show_landmarks = settings["show_landmarks"]
        finally:
            self.camera_thread.mutex.unlock()
    
    def sync_settings_to_thread(self):
        """同步当前 UI 设置到摄像头线程"""
        if not self.camera_thread:
            return
        
        # 获取当前 UI 设置
        modes = ["black", "white", "camera"]
        bg_mode = modes[self.settings_panel.bg_combo.currentIndex()]
        
        self.camera_thread.mutex.lock()
        try:
            self.camera_thread.background_mode = bg_mode
            self.camera_thread.sensitivity_x = self.settings_panel.sens_x_slider.value() / 100
            self.camera_thread.sensitivity_y = self.settings_panel.sens_y_slider.value() / 100
            self.camera_thread.dead_zone = self.settings_panel.dead_slider.value() / 100
            self.camera_thread.mirror_mode = self.settings_panel.mirror_check.isChecked()
            self.camera_thread.show_landmarks = self.settings_panel.landmarks_check.isChecked()
        finally:
            self.camera_thread.mutex.unlock()
    
    def on_frame_ready(self, frame, landmarks, action, ear, mouth_ratio):
        """帧就绪"""
        self.current_landmarks = landmarks
        
        # 转换为 QImage - OpenCV 使用 BGR，需要转换为 RGB
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        
        # 将 BGR 转换为 RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        # 缩放适应标签 (640x480)
        scaled_pixmap = pixmap.scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.video_label.setPixmap(scaled_pixmap)
        self.video_label.setStyleSheet("")  # 清除文字样式
        
        # 更新状态
        if landmarks:
            self.status_face.setText("😊 面部: 已检测")
            self.status_face.setStyleSheet("color: #4CAF50;")
        else:
            self.status_face.setText("😊 面部: 未检测")
            self.status_face.setStyleSheet("color: #f44336;")
        
        if action != MouseAction.NONE:
            binding = ACTION_BINDINGS.get(action)
            if binding:
                self.status_action.setText(f"⚡ 动作: {binding.name}")
                self.status_action.setStyleSheet(f"color: rgb({binding.color[0]}, {binding.color[1]}, {binding.color[2]});")
        else:
            self.status_action.setText("⚡ 动作: 无")
            self.status_action.setStyleSheet("color: #ffffff;")
    
    def on_mouse_moved(self, x, y):
        """鼠标移动"""
        self.status_mouse.setText(f"🖱️ 鼠标: ({x}, {y})")
    
    def on_action_triggered(self, action):
        """动作触发"""
        binding = ACTION_BINDINGS.get(action)
        if binding:
            self.statusBar().showMessage(f"执行动作: {binding.name}", 2000)
            # 更新动作面板显示
            self.action_panel.update_action(action)
            # 同时更新状态栏动作显示
            self.status_action.setText(f"⚡ 动作: {binding.name}")
            self.status_action.setStyleSheet(f"color: rgb({binding.color[0]}, {binding.color[1]}, {binding.color[2]});")
    
    def update_action_duration(self):
        """定时更新动作持续时间显示"""
        # 如果动作面板有当前动作，刷新显示以更新持续时间
        if self.action_panel.action_display.current_action != MouseAction.NONE:
            self.action_panel.action_display.update()
    
    def closeEvent(self, event):
        """关闭事件"""
        # 停止 UI 更新定时器
        if hasattr(self, 'ui_update_timer'):
            self.ui_update_timer.stop()
        self.stop_camera()
        event.accept()


def main():
    # 禁用Qt DPI缩放警告
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # 设置全局字体
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
