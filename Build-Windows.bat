@echo off
setlocal
echo WYLAS Terrain Vision - Windows x64 local build
echo Read COURSE.md and the dependency notices before starting.
echo This downloads third-party dependencies and builds in C:\WYTerrain.
echo Requires 64-bit Python 3.13.12 with py.exe
where.exe pwsh.exe >nul 2>nul
if errorlevel 1 (
    echo Install PowerShell 7.3 or newer and reopen this folder.
    goto failed
)
if exist "C:\WYTerrain" (
    echo C:\WYTerrain already exists. Use the manual setup with a new work folder.
    goto failed
)
choice /M "Download dependencies and build on this computer"
if errorlevel 2 exit /b 0
if errorlevel 1 goto build
exit /b 1
:build
pwsh.exe -NoProfile -File "%~dp0Setup.ps1" -Work "C:\WYTerrain"
if errorlevel 1 goto failed
if not exist "C:\WYTerrain\portable\WYLAS_Terrain_Vision\WYLAS_Terrain_Vision.exe" goto failed
echo Ready. Open C:\WYTerrain\portable\WYLAS_Terrain_Vision\WYLAS_Terrain_Vision.exe
echo Keep the whole application folder together.
pause
exit /b 0
:failed
echo Setup stopped. See COURSE.md and the messages above.
pause
exit /b 1
