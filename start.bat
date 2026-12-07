@echo off
cd /d "%~dp0"
if not exist "data\reviews.csv" (
    python data/generate.py --me yogeshhiwase7@gmail.com
)
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
python -m uvicorn app:app --reload
