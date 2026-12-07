@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 穿戴式眼动控制台
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  echo 还没有安装运行环境。请先双击“安装.bat”，完成后再运行本文件。
  pause
  exit /b 1
)
echo 控制台马上会在浏览器里打开。关闭这个窗口（或在这里按 Ctrl+C）即结束。
echo.
".venv\Scripts\python.exe" -m eyetrack.studio.app %*
if errorlevel 1 pause
