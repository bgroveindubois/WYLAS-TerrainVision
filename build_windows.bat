@echo off
setlocal
cd /d "%~dp0"
if not defined WYLAS_PYTHON set "WYLAS_PYTHON=python"
set "WYLAS_DIST_ROOT=%CD%\dist"
if not "%~1"=="" set "WYLAS_DIST_ROOT=%~f1"
set "PYTHONPATH=%CD%"
set "PYTHONNOUSERSITE=1"
"%WYLAS_PYTHON%" -c "import PyInstaller, PySide6.QtWidgets, CSF_3DFin, laspy, lazrs, rasterio, pyogrio, pyproj, scipy, ezdxf, shapely; assert pyproj.__version__ == '3.8.0', 'This release requires pyproj 3.8.0 for the Qt worker fix.'"
if errorlevel 1 (
    echo Install the pinned dependencies with "%WYLAS_PYTHON%" -m pip install -r requirements.txt
    exit /b 1
)
"%WYLAS_PYTHON%" -m PyInstaller --noconfirm --clean --distpath "%WYLAS_DIST_ROOT%" WYLAS_Terrain_Vision.spec
if errorlevel 1 exit /b %ERRORLEVEL%
set "WYLAS_DIST=%WYLAS_DIST_ROOT%\WYLAS_Terrain_Vision"
if exist "%WYLAS_DIST%\_internal\THIRD_PARTY_NOTICES.txt" copy /y "%WYLAS_DIST%\_internal\THIRD_PARTY_NOTICES.txt" "%WYLAS_DIST%\THIRD_PARTY_NOTICES.txt" >nul
if exist "%WYLAS_DIST%\_internal\licenses\" xcopy /e /i /q /y "%WYLAS_DIST%\_internal\licenses" "%WYLAS_DIST%\licenses" >nul
echo %WYLAS_DIST%\WYLAS_Terrain_Vision.exe
