#!/usr/bin/env python3
"""
摄像头面部动作识别 - 鼠标控制器
通过检测头部姿态和面部动作来控制鼠标

依赖：
- opencv-python
- mediapipe
- pyautogui
- numpy
"""

import cv2
import numpy as np
import pyautogui
import time
import math
import os
import urllib.request
from collections import deque
from enum import Enum, auto
from pathlib import Path

# 配置 pyautogui
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01

# 导入 MediaPipe
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions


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


class FaceMouseController:
    """面部鼠标控制器主类 - 使用 MediaPipe Tasks API"""
    
    # 模型下载地址
    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    
    def __init__(self):
        # 下载并加载模型
        model_path = self._get_model_path()
        
        # 创建 FaceLandmarker 选项
        base_options = BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            running_mode=vision.RunningMode.VIDEO,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        
        # 关键点索引 (MediaPipe Face Mesh 468 点模型)
        # 左眼
        self.LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
        # 右眼
        self.RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
        # 嘴巴
        self.MOUTH_INDICES = [13, 14, 78, 308, 87, 317, 61, 291]
        # 鼻子
        self.NOSE_TIP = 1
        # 下巴
        self.CHIN = 152
        # 脸颊
        self.LEFT_CHEEK = 234
        self.RIGHT_CHEEK = 454
        
        # 屏幕尺寸
        self.screen_width, self.screen_height = pyautogui.size()
        
        # 平滑处理
        self.position_history = deque(maxlen=5)
        
        # 动作检测状态
        self.last_action_time = 0
        self.action_cooldown = 0.8
        self.eye_closed_frames = 0
        self.eye_closed_threshold = 3
        self.mouth_open_frames = 0
        self.mouth_open_threshold = 3
        
        # 鼠标状态
        self.is_dragging = False
        self.last_click_time = 0
        self.double_click_threshold = 0.3
        
        # 校准参数
        self.calibration_data = {
            'center_x': 0.5,
            'center_y': 0.5,
            'sensitivity_x': 1.5,
            'sensitivity_y': 1.5,
        }
        
        # 显示参数
        self.show_landmarks = True
        self.show_info = True
        self.mirror_mode = True
        
        # 帧计数器
        self.frame_count = 0
        
    def _get_model_path(self):
        """获取模型路径，如果不存在则下载"""
        model_dir = Path(__file__).parent / "models"
        model_dir.mkdir(exist_ok=True)
        model_path = model_dir / "face_landmarker.task"
        
        if not model_path.exists():
            print("正在下载面部识别模型...")
            urllib.request.urlretrieve(self.MODEL_URL, model_path)
            print(f"模型已下载到: {model_path}")
        
        return str(model_path)
    
    def calculate_eye_aspect_ratio(self, landmarks, eye_indices):
        """计算眼睛纵横比 (EAR)"""
        points = [landmarks[i] for i in eye_indices]
        
        # 垂直距离
        v1 = math.dist((points[1].x, points[1].y), (points[5].x, points[5].y))
        v2 = math.dist((points[2].x, points[2].y), (points[4].x, points[4].y))
        
        # 水平距离
        h = math.dist((points[0].x, points[0].y), (points[3].x, points[3].y))
        
        ear = (v1 + v2) / (2.0 * h) if h > 0 else 0
        return ear
    
    def calculate_mouth_open_ratio(self, landmarks):
        """计算嘴巴张开程度"""
        top_lip = landmarks[13]
        bottom_lip = landmarks[14]
        mouth_height = math.dist((top_lip.x, top_lip.y), (bottom_lip.x, bottom_lip.y))
        
        left_corner = landmarks[78]
        right_corner = landmarks[308]
        mouth_width = math.dist((left_corner.x, left_corner.y), (right_corner.x, right_corner.y))
        
        ratio = mouth_height / mouth_width if mouth_width > 0 else 0
        return ratio
    
    def detect_head_pose(self, landmarks):
        """检测头部姿态，返回归一化的头部位置 (-1 到 1)"""
        nose = landmarks[self.NOSE_TIP]
        
        # 相对于校准中心的偏移
        offset_x = (nose.x - self.calibration_data['center_x']) * self.calibration_data['sensitivity_x']
        offset_y = (nose.y - self.calibration_data['center_y']) * self.calibration_data['sensitivity_y']
        
        # 限制范围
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
            return MouseAction.NONE
        
        left_ear = self.calculate_eye_aspect_ratio(landmarks, self.LEFT_EYE_INDICES)
        right_ear = self.calculate_eye_aspect_ratio(landmarks, self.RIGHT_EYE_INDICES)
        avg_ear = (left_ear + right_ear) / 2
        
        mouth_ratio = self.calculate_mouth_open_ratio(landmarks)
        
        action = MouseAction.NONE
        
        # 眨眼检测
        if avg_ear < 0.2:
            self.eye_closed_frames += 1
        else:
            if self.eye_closed_frames >= self.eye_closed_threshold:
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
            if self.mouth_open_frames >= self.mouth_open_threshold:
                if not self.is_dragging:
                    action = MouseAction.DOUBLE_CLICK
                else:
                    action = MouseAction.SCROLL_DOWN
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
        
        return action
    
    def execute_action(self, action, mouse_x, mouse_y):
        """执行鼠标动作"""
        if action == MouseAction.NONE:
            return
        
        print(f"执行动作: {action.name}")
        
        if action == MouseAction.LEFT_CLICK:
            pyautogui.click()
        elif action == MouseAction.RIGHT_CLICK:
            pyautogui.rightClick()
        elif action == MouseAction.DOUBLE_CLICK:
            pyautogui.doubleClick()
        elif action == MouseAction.SCROLL_UP:
            pyautogui.scroll(3)
        elif action == MouseAction.SCROLL_DOWN:
            pyautogui.scroll(-3)
        elif action == MouseAction.DRAG_START:
            self.is_dragging = True
            pyautogui.mouseDown()
        elif action == MouseAction.DRAG_END:
            self.is_dragging = False
            pyautogui.mouseUp()
    
    def calibrate(self, landmarks):
        """校准中心位置"""
        if landmarks:
            nose = landmarks[self.NOSE_TIP]
            self.calibration_data['center_x'] = nose.x
            self.calibration_data['center_y'] = nose.y
            print(f"校准完成: 中心位置 ({nose.x:.3f}, {nose.y:.3f})")
    
    def draw_landmarks(self, image, landmarks):
        """在图像上绘制关键点"""
        h, w = image.shape[:2]
        
        # 绘制眼睛
        for idx in self.LEFT_EYE_INDICES:
            pt = landmarks[idx]
            cv2.circle(image, (int(pt.x * w), int(pt.y * h)), 2, (0, 255, 0), -1)
        
        for idx in self.RIGHT_EYE_INDICES:
            pt = landmarks[idx]
            cv2.circle(image, (int(pt.x * w), int(pt.y * h)), 2, (0, 255, 0), -1)
        
        # 绘制嘴巴
        for idx in self.MOUTH_INDICES:
            pt = landmarks[idx]
            cv2.circle(image, (int(pt.x * w), int(pt.y * h)), 2, (255, 0, 0), -1)
        
        # 绘制鼻子
        nose = landmarks[self.NOSE_TIP]
        cv2.circle(image, (int(nose.x * w), int(nose.y * h)), 4, (0, 0, 255), -1)
    
    def draw_info(self, image, action, ear, mouth_ratio):
        """绘制状态信息"""
        h, w = image.shape[:2]
        
        # 背景
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (380, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
        
        # 文字信息
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(image, "=== Face Mouse Controller ===", (20, 35), font, 0.6, (0, 255, 255), 2)
        cv2.putText(image, f"Action: {action.name}", (20, 65), font, 0.5, (255, 255, 255), 1)
        cv2.putText(image, f"Eye EAR: {ear:.3f}", (20, 90), font, 0.5, (255, 255, 255), 1)
        cv2.putText(image, f"Mouth Ratio: {mouth_ratio:.3f}", (20, 115), font, 0.5, (255, 255, 255), 1)
        cv2.putText(image, f"Dragging: {'Yes' if self.is_dragging else 'No'}", (20, 140), font, 0.5, (255, 255, 255), 1)
        cv2.putText(image, "C-Calibrate  L-Landmarks  I-Info  Q-Quit", (20, 170), font, 0.4, (200, 200, 200), 1)
        
        # 动作提示
        if action != MouseAction.NONE:
            cv2.putText(image, f">>> {action.name} <<<", (w//2 - 120, h//2), font, 1, (0, 255, 0), 3)
    
    def run(self):
        """主运行循环"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Cannot open camera")
            return
        
        print("=" * 50)
        print("Face Mouse Controller Started")
        print("=" * 50)
        print("Controls:")
        print("  - Head movement: Control mouse cursor")
        print("  - Blink: Left click")
        print("  - Long blink (0.5s): Right click")
        print("  - Open mouth: Double click")
        print("  - Long open mouth: Start/End drag")
        print("=" * 50)
        print("Hotkeys:")
        print("  C - Calibrate center position")
        print("  L - Toggle landmarks display")
        print("  I - Toggle info display")
        print("  Q - Quit")
        print("=" * 50)
        
        time.sleep(1)
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Cannot read camera frame")
                    break
                
                # 镜像模式
                if self.mirror_mode:
                    frame = cv2.flip(frame, 1)
                
                # 转换为 RGB (MediaPipe 需要 RGB)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 创建 MediaPipe Image
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                # 人脸检测
                self.frame_count += 1
                results = self.detector.detect_for_video(mp_image, self.frame_count)
                
                action = MouseAction.NONE
                ear = 0
                mouth_ratio = 0
                
                if results and results.face_landmarks:
                    landmarks = results.face_landmarks[0]
                    
                    # 检测头部姿态
                    offset_x, offset_y, nose_x, nose_y = self.detect_head_pose(landmarks)
                    
                    # 计算屏幕位置
                    screen_x = self.screen_width * (0.5 + offset_x * 0.5)
                    screen_y = self.screen_height * (0.5 + offset_y * 0.5)
                    
                    # 平滑处理
                    smooth_x, smooth_y = self.smooth_position(screen_x, screen_y)
                    
                    # 移动鼠标
                    pyautogui.moveTo(smooth_x, smooth_y, duration=0.01)
                    
                    # 检测动作
                    action = self.detect_actions(landmarks)
                    self.execute_action(action, smooth_x, smooth_y)
                    
                    # 计算显示值
                    ear = (self.calculate_eye_aspect_ratio(landmarks, self.LEFT_EYE_INDICES) + 
                           self.calculate_eye_aspect_ratio(landmarks, self.RIGHT_EYE_INDICES)) / 2
                    mouth_ratio = self.calculate_mouth_open_ratio(landmarks)
                    
                    # 绘制
                    if self.show_landmarks:
                        self.draw_landmarks(frame, landmarks)
                
                # 显示信息
                if self.show_info:
                    self.draw_info(frame, action, ear, mouth_ratio)
                
                # 显示画面
                cv2.imshow('Face Mouse Controller', frame)
                
                # 键盘控制
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('c') or key == ord('C'):
                    if results and results.face_landmarks:
                        self.calibrate(results.face_landmarks[0])
                elif key == ord('l') or key == ord('L'):
                    self.show_landmarks = not self.show_landmarks
                elif key == ord('i') or key == ord('I'):
                    self.show_info = not self.show_info
                
        except KeyboardInterrupt:
            print("\nProgram interrupted by user")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("Program exited")


class SimpleFaceController(FaceMouseController):
    """简化版面部控制器"""
    
    def __init__(self):
        super().__init__()
        self.dead_zone = 0.15
        
    def detect_head_pose(self, landmarks):
        """简化的头部姿态检测"""
        nose = landmarks[self.NOSE_TIP]
        
        offset_x = (nose.x - 0.5) * 2
        offset_y = (nose.y - 0.5) * 2
        
        # 应用死区
        if abs(offset_x) < self.dead_zone:
            offset_x = 0
        else:
            offset_x = (offset_x - self.dead_zone * (1 if offset_x > 0 else -1)) / (1 - self.dead_zone)
        
        if abs(offset_y) < self.dead_zone:
            offset_y = 0
        else:
            offset_y = (offset_y - self.dead_zone * (1 if offset_y > 0 else -1)) / (1 - self.dead_zone)
        
        # 应用灵敏度
        offset_x *= self.calibration_data['sensitivity_x']
        offset_y *= self.calibration_data['sensitivity_y']
        
        # 限制范围
        offset_x = max(-1, min(1, offset_x))
        offset_y = max(-1, min(1, offset_y))
        
        return offset_x, offset_y, nose.x, nose.y


def main():
    """主函数"""
    import sys
    
    print("Select mode:")
    print("1. Standard mode (recommended)")
    print("2. Simple mode")
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        try:
            choice = input("Enter (1/2) [default: 1]: ").strip() or "1"
        except EOFError:
            choice = "1"
            print(choice)
    
    if choice == "2":
        controller = SimpleFaceController()
    else:
        controller = FaceMouseController()
    
    controller.run()


if __name__ == "__main__":
    main()
