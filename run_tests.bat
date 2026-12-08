@echo off
REM Runs the automated tests and the model speed benchmark. Output goes to test_log.txt.
cd /d "%~dp0"
echo ==== tests started %date% %time% > test_log.txt
.venv\Scripts\python -m pip install -q --retries 10 --find-links wheelhouse pytest==9.2.0 >> test_log.txt 2>&1
.venv\Scripts\python -m pytest -q tests >> test_log.txt 2>&1
echo TESTS_EXIT=%errorlevel% >> test_log.txt
.venv\Scripts\python -m canvas_app.learning.benchmark >> test_log.txt 2>&1
echo BENCH_EXIT=%errorlevel% >> test_log.txt
echo RESULT: DONE >> test_log.txt
