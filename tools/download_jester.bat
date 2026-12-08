@echo off
setlocal enabledelayedexpansion
REM Jester dataset (Qualcomm AI Research, research-use licence). Resumes if interrupted. Log: tools\jester_log.txt
cd /d "%~dp0\.."
set L=tools\jester_log.txt
set B=https://apigwx-aws.qualcomm.com/qsc/public/v1/api/download/software/dataset/AIDataset/Jester
if not exist data\jester mkdir data\jester
echo ==== jester started %date% %time% > %L%
for %%P in (jester-labels 20bnjester-v1-00 20bnjester-v1-01 20bnjester-v1-02) do (
  if not exist data\jester\%%P.ok (
    echo downloading %%P ...
    curl.exe -sSL --retry 50 --retry-all-errors --retry-delay 5 -C - -o data\jester\%%P %B%/%%P >> %L% 2>&1 && echo ok> data\jester\%%P.ok
    echo %%P_EXIT=!errorlevel! >> %L%
  )
)
dir data\jester >> %L% 2>&1
echo RESULT: JESTER_DONE >> %L%
