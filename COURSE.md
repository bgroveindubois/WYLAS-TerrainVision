# Episode 2 · From drone reconstruction to terrain review

## Open your first project

1. Finish the twelve-camera exercise in **WYLAS-PhotogrammetryOpenSFM** through the final stage. Keep the flight folder in place. The generated `SyntheticTerrain.wylas` references the cloud, orthomosaic, calibration and generated photos beside it. A project file alone does not contain those files.
2. Launch the local Terrain Vision folder build. Open **SyntheticTerrain.wylas**. If prompted for the project setup, confirm **WGS 84 / UTM 11N, EPSG:32611**, horizontal metres, ellipsoid metres and grid space. The synthetic project needs no additional shift or geoid correction.
3. Check the primary LAS and the drafting imagery. Toggle each separately. Inspect a textured area and compare the photo evidence with the cloud. Avoid smoothing or snapping until you have confirmed the CRS, heights and units.
4. Use **Save As** to keep your practice edits separate. Track a line, save it, then reopen the saved project to check that the intended layers and coordinates persisted.

For your own flight, use **Step 4 · Work deliverables** in Photogrammetry after the three completed reviews. The automatic transfer requires a single cloud and a single orthomosaic. Turn on **both** merge choices before running Steps 2 and 3 for this exercise. Large jobs can keep the products tiled and import the separate LAS/LAZ and imagery directly. Add the DSM separately for elevation review when needed. Keep original camera photos accessible for any image-based drafting.

## Check the handoff before class

The following command tests the file readers without starting an interactive session. It writes a new report. Use a different file name on a second run. The file locations come from the project itself.

```powershell
$app = 'C:\WYTerrain\portable\WYLAS_Terrain_Vision\WYLAS_Terrain_Vision.exe'
$root = 'C:\WYFlights\Lesson01'
pwsh -NoProfile -File .\Check-Flight.ps1 -Executable $app -Project "$root\SyntheticTerrain.wylas" -Report "$root\Lesson02-check.json"
& $app "$root\SyntheticTerrain.wylas"
```

The check looks for two referenced layers, a point cloud, a colour image, a DSM and matching camera count. Only open trusted project files. The fictional block was generated to test the workflow. It supplies no independently surveyed positions. For field use, establish the survey reference and validate independent checkpoints before issuing a deliverable.

## Check the handoff before drafting

The updated Episode 1 generator fits a simulated control to exercise registration. The field workflow in Photogrammetry requires an applied current shift to publish LAS and imagery. Keep the original handoff directory together. Terrain Vision uses the linked geometry and the saved placement. Applying that shift again to a registered copy would move the site twice.

For real flights, check the horizontal units, height reference and registration before drafting. Inspect single-layer pavement cross sections and verify independent control. The classroom exercise checks file compatibility only.
For a repeat with the same lesson files, use Check-Flight.ps1 with a fresh JSON report name. The default launcher preserves the first report.
