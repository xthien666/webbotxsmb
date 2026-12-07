@echo off
chcp 65001 >nul
title XSMB AI Randomness Arena - Live Server (19 Bot x 5 Vi)
cd /d "%~dp0"

echo ====================================================================
echo   XSMB AI RANDOMNESS ARENA v6.0 — TU DONG CAP NHAT & MO WEB
echo ====================================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [LOI] Khong tim thay Python trong PATH! Hay cai Python 3.10+ roi thu lai.
    pause
    exit /b 1
)

echo [1/3] Kiem tra & cap nhat ket qua XSMB moi nhat (Auto-Settle)...
python -m src.cli arena-auto-settle --retries 1 --retry-wait 0
echo.

echo [2/3] Dam bao ky tiep theo da khoa SHA-256 (Auto-Commit)...
python -m src.cli arena-auto-commit
echo.

rem Kiem tra xem server cong 8000 da chay san chua
netstat -ano | findstr /R /C:":8000 .*LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [3/3] Server web da chay san tai http://127.0.0.1:8000/
    echo Dang mo trinh duyet...
    start "" "http://127.0.0.1:8000/"
    timeout /t 3 >nul
    exit /b 0
)

echo [3/3] Dang khoi dong server web tai http://127.0.0.1:8000/ ...
echo (Luu y: Giu cua so nay mo khi xem web. Dong cua so nay de tat server.)
echo.

rem Tu dong mo trinh duyet sau 3 giay cho server khoi dong xong
start "" /b cmd /c "timeout /t 3 /nobreak >nul & start "" http://127.0.0.1:8000/"

python -m src.cli arena-serve --host 127.0.0.1 --port 8000

echo.
echo [INFO] Server da dung.
pause
