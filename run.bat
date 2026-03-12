@echo off
chcp 65001 >nul
echo ========================================
echo      面部鼠标控制器
echo ========================================
echo.
echo 正在启动...
echo.
uv run face_mouse_controller.py 1
pause
