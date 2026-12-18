@echo off
REM Launch the GapSense AI dashboard with the Python environment that has PyTorch.
REM Override with: set GAPSENSE_PY=C:\path\to\python.exe
cd /d "%~dp0"
if "%GAPSENSE_PY%"=="" set GAPSENSE_PY=E:\gapsense\venv\Scripts\python.exe
"%GAPSENSE_PY%" -m streamlit run app\Home.py
