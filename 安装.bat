@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 安装运行环境（只需要做一次）
set PYTHONUTF8=1
echo 这一步会下载 Python 运行环境和依赖，需要几分钟，只需要做一次。
echo 需要电脑能上网；下载走国内镜像。
echo.
uv --version >nul 2>nul
if errorlevel 1 (
  echo 没有找到 uv。先在终端里运行下面这一行安装它，再双击本文件：
  echo.
  echo     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  echo.
  pause
  exit /b 1
)
uv sync --extra dev --locked --inexact
if errorlevel 1 (
  echo.
  echo 安装没有完成。看上面的报错；网络不稳的话稍后再双击一次即可，已下载的部分不会重来。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import sys, cv2, numpy, pupil_detectors, pye3d, imageio_ffmpeg; print('Python', sys.version.split()[0], '| OpenCV', cv2.__version__, '| numpy', numpy.__version__); print('ffmpeg:', imageio_ffmpeg.get_ffmpeg_exe())"
if errorlevel 1 (
  echo.
  echo 依赖没有装全。请把上面的输出发给我。
  pause
  exit /b 1
)
echo.
echo 安装完成。以后使用时双击“启动.bat”。
pause
