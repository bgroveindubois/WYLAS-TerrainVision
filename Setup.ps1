#requires -Version 7.3
<#
.SYNOPSIS
Create a local Windows folder build of WYLAS Terrain Vision.
.EXAMPLE
pwsh -File ./Setup.ps1 -Work C:\WYTerrain
#>
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Work,
      [string]$Python, [string]$Wheelhouse, [string]$Geoid18Grid, [switch]$DownloadGeoid18)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if (!$IsWindows -or [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') { throw 'Use Windows x64.' }
if ($Geoid18Grid -and $DownloadGeoid18) { throw 'Specify a local grid or request a grid download.' }
$root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Work)
if ((Test-Path -LiteralPath $root) -or $root.StartsWith($PSScriptRoot+'\',[StringComparison]::OrdinalIgnoreCase) -or
    $root -notmatch '^[A-Za-z]:[\\/][a-zA-Z0-9_./\\-]+$' -or $root.Length -gt 65) {
    throw 'Choose a new short local directory outside the checkout, with no spaces. Try C:\WYTerrain.'
}
if (!$Python) {
    $Python = & py -3.13 -I -B -c 'import sys;print(sys.executable)'
    if ($LASTEXITCODE) { throw 'Install the Windows x64 release of Python 3.13.12 or supply -Python.' }
}
$Python=(Resolve-Path -LiteralPath $Python).ProviderPath
& $Python -I -B -c 'import sys, platform; assert sys.version_info[:3] == (3,13,12) and platform.machine() == "AMD64", "Install Windows x64 CPython 3.13.12."'
if ($LASTEXITCODE) { throw 'Incorrect Python version or architecture.' }
if ($Wheelhouse) { $Wheelhouse=(Resolve-Path -LiteralPath $Wheelhouse).ProviderPath }
$null=New-Item -ItemType Directory -Path $root
$source=Join-Path $root 'src'
$prefix=Join-Path $root 'venv'
$dist=Join-Path $root 'portable'
$stage=Join-Path $dist 'WYLAS_Terrain_Vision'
$gridSha='fa9a407ac7ee3f5a3694008e4bcd09ce9cc250452f0c3b11700a4960340abce2'
if ($DownloadGeoid18) {
    $Geoid18Grid=Join-Path $root 'us_noaa_g2018u0.tif'
    Invoke-WebRequest 'https://cdn.proj.org/us_noaa_g2018u0.tif' -OutFile $Geoid18Grid
}
if ($Geoid18Grid) {
    $Geoid18Grid=(Resolve-Path -LiteralPath $Geoid18Grid).ProviderPath
    if ((Get-FileHash -LiteralPath $Geoid18Grid).Hash -ne $gridSha) { throw 'GEOID18 file failed SHA-256 verification.' }
}
# Never give PyInstaller a survey job folder or a recursive copy of a working directory.
$null=New-Item -ItemType Directory -Path $source
foreach ($f in Get-ChildItem -LiteralPath $PSScriptRoot -File) {
    if ($f.Extension -in '.py','.spec','.bat' -or $f.Name -in 'LICENSE','README.md','THIRD_PARTY_NOTICES.txt','version_info.txt','requirements.txt','requirements.win64.lock.txt') {
        Copy-Item -LiteralPath $f.FullName -Destination $source
    }
}
foreach ($f in Get-ChildItem -LiteralPath "$PSScriptRoot/resources" -Recurse -File) {
    $relative=[IO.Path]::GetRelativePath($PSScriptRoot,$f.FullName).Replace('\','/')
    if ($relative -notin 'resources/WYLAS.ico','resources/WYLASKeys.lsp','resources/survey_features.json' -and
        $relative -notmatch '^resources/licenses/(Bazazian|Potree|Qt)/[a-zA-Z0-9_.-]+\.txt$') {continue}
    $path=Join-Path $source $relative
    $null=[IO.Directory]::CreateDirectory((Split-Path -Parent $path))
    Copy-Item -LiteralPath $f.FullName -Destination $path
}
$env:PYTHONPATH=$env:PYTHONHOME=$env:GDAL_DATA=$env:PROJ_LIB=$env:PROJ_DATA=$null
$env:PYTHONNOUSERSITE='1'
$env:PROJ_NETWORK='OFF'
$env:PYINSTALLER_CONFIG_DIR=Join-Path $root 'cache'
$env:WYLAS_GEOID18_GRID=$Geoid18Grid
& $Python -I -B -m venv --copies $prefix
if ($LASTEXITCODE) { throw 'Could not create the local build environment.' }
$env:WYLAS_PYTHON=Join-Path $prefix 'Scripts/python.exe'
$mode=if ($Wheelhouse) { @('--no-index','--find-links',$Wheelhouse) } else { @('--index-url','https://pypi.org/simple') }
& $env:WYLAS_PYTHON -I -B -m pip --isolated --disable-pip-version-check install --only-binary=:all: --no-compile --require-hashes -r "$source/requirements.win64.lock.txt" @mode
if ($LASTEXITCODE) { throw 'A pinned Windows wheel could not be installed. Keep the hashes intact.' }
& $env:WYLAS_PYTHON -I -B -m pip --isolated --disable-pip-version-check check
if ($LASTEXITCODE) { throw 'Dependency graph validation failed.' }
Push-Location -LiteralPath $source
try {
    & ./build_windows.bat $dist
    if ($LASTEXITCODE -or !(Test-Path -LiteralPath "$stage/WYLAS_Terrain_Vision.exe")) { throw 'The portable folder build failed.' }
} finally { Pop-Location }
Copy-Item -LiteralPath "$PSScriptRoot/LICENSE","$PSScriptRoot/COURSE.md" -Destination $stage
Write-Host "Your local Terrain Vision is at $stage/WYLAS_Terrain_Vision.exe. Keep _internal beside the program."
