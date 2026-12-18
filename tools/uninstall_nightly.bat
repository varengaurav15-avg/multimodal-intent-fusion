@echo off
rem Removes the nightly self-learning schedule (learning from use goes on; nothing is retrained).
cd /d "%~dp0.."
schtasks /delete /tn "Nova nightly learning" /f > tools\install_nightly_log.txt 2>&1
type tools\install_nightly_log.txt
pause
