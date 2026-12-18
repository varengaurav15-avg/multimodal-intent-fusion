@echo off
REM Stop the demo starting by itself at log-in. Log: tools\uninstall_autostart_log.txt
cd /d "%~dp0.."
powershell -NoProfile -Command "Unregister-ScheduledTask -TaskName 'TF-1 demo autostart' -Confirm:$false; 'removed'" > tools\uninstall_autostart_log.txt 2>&1
type tools\uninstall_autostart_log.txt
pause
