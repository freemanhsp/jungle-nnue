@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if not errorlevel 1 (
  py -3 "%~dp0download_resources.py" %*
) else (
  python "%~dp0download_resources.py" %*
)
set rc=%errorlevel%
echo.
echo Exit code: %rc%. See the download report in references/research (or your --output path).
exit /b %rc%
