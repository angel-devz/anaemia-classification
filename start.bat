@echo off
title Anaemia Classifier
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

echo [1/3] Installing required packages...
python -m pip install -q pandas numpy scikit-learn matplotlib seaborn joblib streamlit kagglehub
if errorlevel 1 (
    echo Package install failed. Is Python installed and on PATH?
    pause
    exit /b 1
)

if exist anaemia_model.pkl (
    echo [2/3] Model already trained - skipping. Delete anaemia_model.pkl to retrain.
) else (
    echo [2/3] Training model...
    python train.py
    if errorlevel 1 (
        echo Training failed.
        pause
        exit /b 1
    )
)

echo [3/3] Starting app at http://localhost:8501  (close this window to stop)
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8501"
python -m streamlit run app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
pause
