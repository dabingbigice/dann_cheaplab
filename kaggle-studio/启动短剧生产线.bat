@echo off
chcp 65001 >nul
setlocal
set "KS=%~dp0"
set "ROOT=%~dp0.."
set "VIDEO_STUDIO_PORT=8801"
set "VIDEO_STUDIO_KERNEL_NAME=dann-cheaplab-gen"
set "VIDEO_STUDIO_KAGGLE_STATE=%USERPROFILE%\.workbuddy\skills\dann-kaggle\state"
set "VIDEO_STUDIO_KAGGLE_CRED_DIR=%USERPROFILE%\.workbuddy\skills\dann-kaggle\cred"
set "KG_SKILL_DIR=%USERPROFILE%\.workbuddy\skills\dann-kaggle\skill"
set "VIDEO_MAIL_CONFIG=%USERPROFILE%\.workbuddy\skills\dann-kaggle\mail.json"
set "PYW=C:\Users\Administrator\.workbuddy\binaries\python\versions\3.13.12\pythonw.exe"
if not exist "%PYW%" set "PYW=pythonw"
start "" /D "%KS%" "%PYW%" -u server.py
timeout /t 3 /nobreak >nul
rem 已改造为 DANN CheapLab 云端训练控制台：不再自动启动短剧持续生产守护（避免占用 Kaggle GPU 额度）
rem 如需短剧生产守护，可手动运行：python -u drama_runner.py --strategy parallel --res fast
start "" "http://127.0.0.1:8801/train"
endlocal
