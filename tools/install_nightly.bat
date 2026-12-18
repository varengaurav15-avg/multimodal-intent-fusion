@echo off
rem Schedules the nightly self-learning (tools\nightly_learn.bat) every day at 3 am. Runs only when
rem the laptop is plugged in; wakes it from sleep if needed. Run uninstall_nightly.bat to remove it.
cd /d "%~dp0.."
set LOG=tools\install_nightly_log.txt
powershell -NoProfile -ExecutionPolicy Bypass -Command "$a = New-ScheduledTaskAction -Execute '%CD%\tools\nightly_learn.bat' -WorkingDirectory '%CD%'; $t = New-ScheduledTaskTrigger -Daily -At 3am; $s = New-ScheduledTaskSettingsSet -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Hours 4); Register-ScheduledTask -TaskName 'Nova nightly learning' -Action $a -Trigger $t -Settings $s -Force | Out-Null; Get-ScheduledTask -TaskName 'Nova nightly learning' | Select-Object TaskName, State" > "%LOG%" 2>&1
type "%LOG%"
echo.
echo  Scheduled: every night at 3 am (only when plugged in). Results in tools\nightly_learn_log.txt
pause
