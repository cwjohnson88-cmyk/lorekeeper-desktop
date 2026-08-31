@echo off
REM ============================================================
REM  Lets your phone reach Lorekeeper Desktop over your Wi-Fi.
REM  It opens inbound TCP port 8756 in the Windows Firewall.
REM  Run this ONCE. It will ask for administrator permission.
REM ============================================================

net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Requesting administrator permission...
    powershell -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

echo Adding firewall rule for port 8756...
netsh advfirewall firewall delete rule name="Lorekeeper Desktop 8756" >nul 2>&1
netsh advfirewall firewall add rule name="Lorekeeper Desktop 8756" dir=in action=allow protocol=TCP localport=8756 profile=any
echo.
echo Done. Your phone can now reach the desktop on port 8756.
echo You can close this window.
pause
