@echo off
REM Launch U.L.T.R.O.N. (no console window). First launch installs pywebview automatically.
REM For console output / errors run:  python ultron.py
cd /d "%~dp0"
if exist "C:\Python313\pythonw.exe" (
    start "" "C:\Python313\pythonw.exe" ultron.py
) else (
    start "" pythonw ultron.py
)
