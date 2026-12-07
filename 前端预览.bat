@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 穿戴式眼动控制台（无相机试用）
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  echo 还没有安装运行环境。请先双击“安装.bat”，完成后再运行本文件。
  pause
  exit /b 1
)
echo 这是正式程序的“合成画面”模式：不需要接相机，屏幕画面和眼动都由程序生成，
echo 用来熟悉操作流程，也用来确认这台电脑能正常运行程序。页面上会标着“合成画面”。
echo 现场使用时双击“启动.bat”。关闭这个窗口（或在这里按 Ctrl+C）即结束。
echo.
".venv\Scripts\python.exe" -m eyetrack.studio.app --synthetic %*
if errorlevel 1 pause
