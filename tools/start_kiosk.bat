@echo off
REM Demo / kiosk start: the server in a minimised window, then the app full screen in its own window
REM (Microsoft Edge app mode: no tabs, no address bar). Press Alt+F4 to close the app window; close the
REM minimised "TF-1 server" window to stop everything. Log: tools\start_kiosk_log.txt
cd /d "%~dp0.."
echo ==== kiosk start %date% %time% > tools\start_kiosk_log.txt
set NO_BROWSER=1
start "TF-1 server" /min cmd /c run_server.bat %*
echo Waiting for the server (up to 4 minutes the first time)...
powershell -NoProfile -Command "$t=Get-Date; while(((Get-Date)-$t).TotalSeconds -lt 240){ try { $c=New-Object Net.Sockets.TcpClient('127.0.0.1',8765); $c.Close(); exit 0 } catch { Start-Sleep -Seconds 2 } }; exit 1" >> tools\start_kiosk_log.txt 2>&1
if errorlevel 1 (
  echo SERVER_NOT_UP >> tools\start_kiosk_log.txt
  echo The server did not start. See server_log.txt
  pause
  exit /b 1
)
echo SERVER_UP >> tools\start_kiosk_log.txt
start "" msedge --app=http://127.0.0.1:8765 --start-fullscreen --autoplay-policy=no-user-gesture-required
if errorlevel 1 start "" http://127.0.0.1:8765
