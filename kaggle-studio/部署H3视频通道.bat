@echo off
chcp 65001 >nul
setlocal
rem 路径相对本脚本推导；需要指定解释器时设 VIDEO_STUDIO_PY
for %%I in ("%~dp0.") do set "STUDIO=%%~fI"
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
if not defined VIDEO_STUDIO_PY set "VIDEO_STUDIO_PY=python"
if not defined VIDEO_STUDIO_PORT set "VIDEO_STUDIO_PORT=8801"
if not defined VIDEO_STUDIO_KERNEL_NAME set "VIDEO_STUDIO_KERNEL_NAME=dann-cheaplab-gen"
if not defined VIDEO_STUDIO_KAGGLE_STATE set "VIDEO_STUDIO_KAGGLE_STATE=%USERPROFILE%\.workbuddy\skills\dann-kaggle\state"
if not defined VIDEO_STUDIO_KAGGLE_CRED_DIR set "VIDEO_STUDIO_KAGGLE_CRED_DIR=%USERPROFILE%\.workbuddy\skills\dann-kaggle\cred"
if not defined KG_SKILL_DIR set "KG_SKILL_DIR=%USERPROFILE%\.workbuddy\skills\dann-kaggle\skill"
if not defined VIDEO_MAIL_CONFIG set "VIDEO_MAIL_CONFIG=%USERPROFILE%\.workbuddy\skills\dann-kaggle\mail.json"
set "PY=%VIDEO_STUDIO_PY%"
set "PORT=%VIDEO_STUDIO_PORT%"

echo ============================================================
echo   MiniMax-H3 视频通道 - 一键部署
echo   流程: 检查会话 -^> 引导部署 -^> 自检 -^> 保活
echo   说明: kaggle-studio\H3_部署说明.md
echo ============================================================
echo.

powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -Uri http://127.0.0.1:%PORT%/api/ping -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" >nul 2>nul
if not %errorlevel%==0 (
  echo [1/4] %PORT% 服务未运行，正在启动...
  pushd "%STUDIO%"
  start "AI-DRAMA-%PORT%" /min "%PY%" -u server.py
  popd
  timeout /t 5 >nul
) else (
  echo [1/4] %PORT% 服务已在运行
)

cd /d "%STUDIO%"
echo.
echo [2/4] 检查 Kaggle 会话与保活状态...
"%PY%" h3_cli.py status
if errorlevel 1 (
  echo.
  echo 会话或服务不可用：请先在 http://127.0.0.1:%PORT%/video 粘贴新的 Jupyter Proxy URL 再重跑本脚本
  pause
  exit /b 1
)

echo.
echo [3/4] 部署自检...
"%PY%" h3_cli.py verify
if errorlevel 1 (
  echo.
  echo 自检未通过，执行一键引导（首次约 5 分钟，权重落 /root/h3models）...
  "%PY%" h3_cli.py deploy
  echo 引导已启动，稍后用 h3_cli.py verify 复查；页面卡片可看实时进度
)

echo.
echo [4/4] 打开视频工坊...
start "" http://127.0.0.1:%PORT%/video
echo 完成。生成入口：视频工坊右侧「MiniMax H3」卡片。
pause
