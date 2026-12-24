#requires -Version 7.3
param([Parameter(Mandatory)][string]$Executable,
      [Parameter(Mandatory)][string]$Project,
      [Parameter(Mandatory)][string]$Report)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$app=(Resolve-Path -LiteralPath $Executable).ProviderPath
$file=(Resolve-Path -LiteralPath $Project).ProviderPath
$out=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Report)
$job=Split-Path -Parent $file
if ((Test-Path -LiteralPath $out) -or [IO.Path]::GetExtension($out) -ne '.json') { throw 'Choose a new JSON report.' }
$projectData=Get-Content -LiteralPath $file -Raw | ConvertFrom-Json -Depth 64
if ($projectData.schema -ne 1 -or $projectData.datasets.Count -ne 2 -or
    $projectData.settings.pix4d_photos.images.Count -ne 12 -or
    $projectData.settings.studio_handoff.grid_crs -ne 'EPSG:32611' -or
    $projectData.settings.studio_handoff.surface_height_reference -ne 'Ellipsoid height') {
    throw 'Use the original Episode 1 synthetic handoff with twelve images, two layers, UTM 11N and ellipsoid heights.'
}
function Resolve-Product([string]$Path) {
    $absolute=[IO.Path]::GetFullPath($Path,$job)
    if (!$absolute.StartsWith($job+'\',[StringComparison]::OrdinalIgnoreCase) -or !(Test-Path -LiteralPath $absolute -PathType Leaf)) {
        throw 'Missing or external course product. Generate the flight in its current folder.'
    }
    $absolute
}
$las=Resolve-Product $projectData.datasets[0].path
$ortho=Resolve-Product $projectData.datasets[1].path
$dsm=Resolve-Product (Join-Path (Split-Path -Parent $ortho) 'dsm.tif')
$cameras=Resolve-Product $projectData.settings.pix4d_photos.camera_export
$photos=$projectData.settings.pix4d_photos.flights_root
foreach ($entry in $projectData.settings.pix4d_photos.images) {
    $photo=Resolve-Product ([IO.Path]::GetFullPath($entry.path,$photos))
    if ((Get-FileHash -LiteralPath $photo).Hash -ne $entry.sha256) { throw 'A synthetic photo no longer matches the handoff.' }
}
if ((Get-FileHash -LiteralPath $las).Hash -ne $projectData.settings.studio_handoff.cloud_sha256 -or
    (Get-FileHash -LiteralPath $ortho).Hash -ne $projectData.settings.studio_handoff.ortho_sha256) { throw 'The referenced point cloud or orthomosaic changed after handoff.' }
$start=[Diagnostics.ProcessStartInfo]::new($app)
$start.UseShellExecute=$false
$start.WorkingDirectory=$job
foreach ($arg in '--course-check',$out,$file,$las,$ortho,$dsm,$cameras) { $start.ArgumentList.Add($arg) }
foreach ($key in @($start.Environment.Keys)) {
    if ($key -match '^(PYTHON|GDAL_|PROJ_|WYLAS_|QT_|CONDA|MAMBA)') { $null=$start.Environment.Remove($key) }
}
$start.Environment['PATH']="$env:WINDIR/System32;$env:WINDIR;$env:WINDIR/System32/Wbem"
$process=[Diagnostics.Process]::Start($start)
try {
    if (!$process.WaitForExit(120000)) { throw 'The reader check is still running. Check for a Windows prompt.' }
    if ($process.ExitCode -ne 0) { throw "Reader returned $($process.ExitCode). Check the application and report." }
} finally { $process.Dispose() }
$receipt=Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
if (!$receipt.ok -or $receipt.files.Count -ne 5) { throw 'The native reader did not accept all five products.' }
$a,$b,$c,$d,$e=$receipt.files
if ($a.datasets -ne 2 -or !$b.hasCrs -or $b.pointCount -ne $projectData.datasets[0].metadata.point_count -or
    !$c.rgb -or $d.rgb -or $d.bands -ne 1 -or $c.width -ne $d.width -or $c.height -ne $d.height -or
    $c.epsg -ne 32611 -or $d.epsg -ne 32611 -or $e.cameraCount -ne 12) { throw 'Course file metadata disagrees.' }
foreach ($spacing in ($c.spacing + $d.spacing)) {
    if ([Math]::Abs($spacing - 0.2) -gt 0.000001) { throw 'Expected a 0.2 m grid for this exercise.' }
}
Write-Host "Episode 2 passed. $($b.pointCount) points, $($c.width) x $($c.height) ortho and DSM in EPSG:32611, twelve paired cameras."
