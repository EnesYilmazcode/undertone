@echo off
rem Overnight pilot. Each pass resumes from results\pilot_*.jsonl and retries anything that errored
rem (for example Claude and GPT before the Marketplace permission lands).
cd /d "%~dp0"
for /L %%p in (1,1,10) do (
  echo ===== pass %%p %date% %time% >> results\progress.log
  python run.py --n 12 --workers 32 >> results\overnight.out 2>&1
  python analyze.py >> results\overnight.out 2>&1
  findstr /C:"ERROR" results\pass_errors.txt >nul 2>&1 || goto done
  timeout /t 900 /nobreak >nul
)
:done
echo ===== finished %date% %time% >> results\progress.log
