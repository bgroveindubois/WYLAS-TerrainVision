@echo off
setlocal
echo Open the Episode 1 handoff in the Terrain Vision reader and check the linked files.
echo This check uses the default build locations in COURSE.md.
choice /M "Run the classroom exercise"
if errorlevel 2 exit /b 0
if not errorlevel 1 exit /b 1
pwsh.exe -NoProfile -File "%~dp0Check-Flight.ps1" -Executable "C:\WYTerrain\portable\WYLAS_Terrain_Vision\WYLAS_Terrain_Vision.exe" -Project "C:\WYFlights\Lesson01\SyntheticTerrain.wylas" -Report "C:\WYFlights\Lesson01\episode2-verification.json"
if errorlevel 1 (
    echo Exercise stopped. Keep your existing files and see COURSE.md.
    pause
    exit /b 1
)
echo Open C:\WYFlights\Lesson01\SyntheticTerrain.wylas in Terrain Vision to start drafting.
pause
exit /b 0
