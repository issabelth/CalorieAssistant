@echo off
REM Uruchamia asystenta kalorii. Ollama musi działać w tle.
cd /d "%~dp0"
.venv\Scripts\python.exe -m streamlit run streamlit_app.py --browser.gatherUsageStats=false
