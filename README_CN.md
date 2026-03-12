# FaceHalo - 面部鼠标控制器

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English Documentation](README.md)

FaceHalo 是一个面部控制鼠标系统，让你可以通过面部手势和头部动作来免提控制电脑。

## 功能特点

- 🖱️ **鼠标控制**：通过头部移动控制光标位置
- 👁️ **眨眼检测**：检测眼睛眨动和闭合
- 👄 **嘴部手势**：检测张嘴动作来执行操作
- 🎨 **多种显示模式**：黑色幕布、白色幕布或摄像头画面
- ⚙️ **可调灵敏度**：自定义 X/Y 轴灵敏度和死区
- 🪞 **镜像模式**：水平翻转视频，交互更自然

## 动作绑定

| 动作 | 触发条件 | 绑定状态 |
|------|----------|----------|
| 双击 | 快速张嘴 (Ratio > 0.3, 3帧) | ✅ 已绑定 |
| 结束拖拽 | 长张嘴 0.6秒 (20帧) | ✅ 已绑定 |
| 眨眼 | 眨眼 (EAR < 0.2, 3帧) | 👁️ 仅展示 |
| 长闭眼睛 | 闭眼 0.5秒 (15帧) | 👁️ 仅展示 |
| 长张嘴 | 张嘴 0.6秒 (20帧) | 👁️ 仅展示 |

> **注意**：标记为"仅展示"的动作会被识别但不会触发鼠标操作，以防止误触。

## 系统要求

- Python 3.8+
- 摄像头
- Windows / macOS / Linux

## 安装方法

1. 克隆仓库：
```bash
git clone https://github.com/yourusername/FaceHalo.git
cd FaceHalo
```

2. 创建虚拟环境（推荐）：
```bash
python -m venv .venv
```

3. 激活虚拟环境：
- Windows:
```bash
.venv\Scripts\activate
```
- macOS/Linux:
```bash
source .venv/bin/activate
```

4. 安装依赖：
```bash
pip install -r requirements.txt
```

## 使用方法

### 图形界面版本（推荐）

运行带有完整设置的 UI 版本：

```bash
python face_mouse_ui.py
```

或使用批处理文件（Windows）：
```bash
run_ui.bat
```

### 命令行版本

运行命令行版本：

```bash
python face_mouse_controller.py
```

选择模式：
- **1. 标准模式**（推荐）：使用校准中心点
- **2. 简单模式**：使用屏幕中心，带死区

### 控制快捷键

| 快捷键 | 功能 |
|--------|------|
| `C` | 校准中心位置 |
| `L` | 切换骨骼显示 |
| `I` | 切换信息显示 |
| `Q` | 退出 |

### 图形界面设置

- **背景模式**：选择黑色幕布、白色幕布或摄像头画面
- **灵敏度**：调整 X/Y 轴灵敏度 (0.5 - 3.0)
- **死区**：设置死区以防止抖动 (0.0 - 0.5)
- **镜像模式**：水平翻转视频
- **显示面部骨骼**：切换面部骨骼显示

## 工作原理

1. **面部检测**：使用 MediaPipe Face Mesh 检测 468 个面部关键点
2. **头部姿态**：计算相对于校准中心的头部位置
3. **鼠标移动**：将头部位置映射到屏幕坐标
4. **手势识别**：检测眨眼和张嘴动作
5. **动作执行**：根据识别的手势触发鼠标操作

## 项目结构

```
FaceHalo/
├── face_mouse_controller.py    # 命令行版本
├── face_mouse_ui.py            # 图形界面版本 (PyQt6)
├── requirements.txt            # Python 依赖
├── run.bat                     # Windows 批处理文件 (命令行)
├── run_ui.bat                  # Windows 批处理文件 (图形界面)
├── models/                     # 面部关键点模型（自动下载）
├── README.md                   # 英文文档
├── README_CN.md                # 中文文档
└── .gitignore                  # Git 忽略文件
```

## 常见问题

### 摄像头未检测到
- 确保摄像头已连接且未被其他应用占用
- 尝试在代码中更改摄像头索引（默认是 0）

### 面部未检测到
- 确保光线条件良好
- 正对摄像头
- 尝试校准中心位置（按 `C` 或点击"校准"按钮）

### 光标太灵敏/抖动
- 增大死区值
- 降低灵敏度
- 启用平滑处理（内置 5 帧平均）

### 动作误触发
- 只有必要的动作（双击、结束拖拽）绑定了鼠标操作
- 其他动作会被识别但不会触发鼠标操作

## 安全提示

- ⚠️ **安全开关**：将鼠标移动到屏幕角落可紧急停止
- ⚠️ 始终保持面部在摄像头视野内
- ⚠️ 定期休息以避免眼睛疲劳

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

## 致谢

- [MediaPipe](https://mediapipe.dev/) 提供面部关键点检测
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) 提供图形界面
- [PyAutoGUI](https://pyautogui.readthedocs.io/) 提供鼠标控制

## 贡献

欢迎贡献！请随时提交 Pull Request。

---

用 ❤️ 制作 by [Your Name]
