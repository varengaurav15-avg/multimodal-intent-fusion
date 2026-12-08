@echo off
REM Collects GPU, driver, disk, Ollama, Node and network info into tools\sysinfo_log.txt
cd /d "%~dp0\.."
set L=tools\sysinfo_log.txt
echo ==== %date% %time% > %L%
echo ---- GPU >> %L%
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,compute_cap --format=csv >> %L% 2>&1
nvidia-smi >> %L% 2>&1
echo ---- DISK >> %L%
powershell -NoProfile -Command "Get-PSDrive -PSProvider FileSystem | Format-Table Name,Used,Free -AutoSize" >> %L% 2>&1
echo ---- OLLAMA >> %L%
where ollama >> %L% 2>&1
ollama --version >> %L% 2>&1
ollama list >> %L% 2>&1
echo ---- NODE >> %L%
where node >> %L% 2>&1
node --version >> %L% 2>&1
echo ---- PYTHON >> %L%
py -0p >> %L% 2>&1
echo ---- CPU RAM >> %L%
powershell -NoProfile -Command "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | Format-List; (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB" >> %L% 2>&1
echo ---- NETWORK SPEED (PyPI, 20 s max) >> %L%
curl.exe -s -o NUL --max-time 20 -w "bytes=%%{size_download} speed_Bps=%%{speed_download}\n" https://files.pythonhosted.org/packages/source/n/numpy/numpy-2.2.0.tar.gz >> %L% 2>&1
echo RESULT: DONE >> %L%
