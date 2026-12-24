# WYLAS Terrain Vision

**Surveying Without Subscriptions · Episode 2 · Windows x64**

**First lesson** [WYLAS-PhotogrammetryOpenSFM](https://github.com/bgroveindubois/WYLAS-PhotogrammetryOpenSFM) supplies the twelve-camera exercise and creates your `SyntheticTerrain.wylas` project.

Open a WYLAS Photogrammetry project handoff or work directly with LAS/LAZ and GeoTIFFs. Review the relationship between the cloud, imagery and calibrated cameras before tracing linework. This course build starts from the 0.3.89 drafting application.

## Build a local Windows portable

Use a Windows x64 workstation with [CPython 3.13.12](https://www.python.org/downloads/release/python-31312/) and [PowerShell 7.3+](https://github.com/PowerShell/PowerShell/releases). In GitHub Desktop, choose **Repository → Show in Explorer**. Open PowerShell in that folder, review the script and [third-party notices](THIRD_PARTY_NOTICES.txt), then choose a fresh working directory outside the source tree.

```powershell
pwsh -NoProfile -File .\Setup.ps1 -Work C:\WYTerrain
& C:\WYTerrain\portable\WYLAS_Terrain_Vision\WYLAS_Terrain_Vision.exe
```

Setup downloads the 29 locked Windows Python wheels with hash checks, installs them in a private virtual environment and creates a Windows folder application. You can also supply an offline folder of matching wheels with `-Wheelhouse` and an explicit interpreter with `-Python`. Use a new work folder for a retry. The optional `-DownloadGeoid18` adds a verified NOAA GEOID18 CONUS grid. You can use `-Geoid18Grid` with a local copy instead. The fictional block from Episode 1 uses ellipsoid heights and needs no geoid conversion.

Keep the folder containing the EXE, `_internal`, and the notices together. The output runs from a different folder on this computer. Keep your compiled runtime for local use. The repository contains the software source, the instructions and the library notices. It excludes private development history, third-party installers, old release ZIPs and client projects.

**Continue with [Episode 2 · Open the flight from Photogrammetry](COURSE.md).** The [MIT license](LICENSE) covers original WYLAS code. Third-party libraries and adapted materials retain their respective terms and credits. Keep the [Qt notice](resources/licenses/Qt/NOTICE.txt), [point styling license](resources/licenses/Potree/BSD-2-Clause.txt) and [edge extraction license](resources/licenses/Bazazian/MIT.txt).

## Classroom check

On Windows x64 the clean course build accepted the generated project, a cloud of 81,426 points, the RGB orthomosaic and single-band DSM on the same 751 × 552 grid, and 12 calibrated cameras. The project uses EPSG:32611 and ellipsoid heights in metres. The values are a worked example. Reconstruction counts can vary with the native build, hardware and settings.
