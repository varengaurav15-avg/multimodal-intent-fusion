@echo off
REM Start the demo automatically when this Windows user logs in (a "kiosk" laptop).
REM Undo with tools\uninstall_autostart.bat. Log: tools\install_autostart_log.txt
cd /d "%~dp0.."
echo ==== %date% %time% > tools\install_autostart_log.txt
powershell -NoProfile -Command "$a=New-ScheduledTaskAction -Execute '%CD%\tools\start_kiosk.bat' -WorkingDirectory '%CD%'; $t=New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME; $s=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 0); Register-ScheduledTask -TaskName 'TF-1 demo autostart' -Action $a -Trigger $t -Settings $s -Force | Out-Null; 'OK'" >> tools\install_autostart_log.txt 2>&1
type tools\install_autostart_log.txt
echo.
echo The demo will now start by itself when you log in. Remove: tools\uninstall_autostart.bat
pause
