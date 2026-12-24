"""Read explicitly supplied course artifacts without opening the graphical workspace."""

import json
from pathlib import Path


def inspect_input(path):
    if not path.is_file():
        raise ValueError("Missing input")
    suffix = path.suffix.casefold()
    if suffix in (".las", ".laz"):
        from geo_io import inspect_dataset
        dataset = inspect_dataset(path)
        count = dataset.metadata["point_count"]
        if count <= 0:
            raise ValueError("Empty cloud")
        return {"kind": dataset.kind, "pointCount": count, "bounds": dataset.metadata["bounds"],
                "hasCrs": bool(dataset.embedded_crs)}
    if suffix in (".tiff", ".tif"):
        import rasterio
        with rasterio.open(path) as raster:
            rgb = {"red", "green", "blue"} <= {item.name for item in raster.colorinterp}
            if not raster.crs or raster.width <= 0 or raster.height <= 0:
                raise ValueError("Missing raster grid")
            if rgb:
                from draft_imagery import inspect_imagery
                dataset = inspect_imagery(path)
            else:
                from geo_io import inspect_dataset
                dataset = inspect_dataset(path)
            return {"kind": dataset.kind, "width": raster.width, "height": raster.height,
                    "bands": raster.count, "rgb": rgb, "spacing": list(raster.res), "epsg": raster.crs.to_epsg()}
    if suffix in (".wylas", ".wylasterrain"):
        from project_data import Project
        data = json.loads(path.read_text("utf-8-sig"))
        if any(data.get(key) for key in ("survey_registry", "tins", "point_cloud_edits", "cloud_edits")):
            raise ValueError("Course projects must contain direct product references only")
        project = Project.load(path)
        return {"kind": "Terrain project", "datasets": len(project.datasets),
                "layerKinds": sorted({entry.kind for entry in project.datasets})}
    if path.name.lower().endswith("_calibrated_camera_parameters.txt"):
        from pix4d_photo import read_cameras
        cameras = read_cameras(path)
        if not cameras:
            raise ValueError("No cameras")
        return {"kind": "Calibrated cameras", "cameraCount": len(cameras)}
    raise ValueError("Unsupported input type")


def verify(arguments):
    if len(arguments) < 2:
        return 2
    report, *inputs = map(Path, arguments)
    if report.suffix.lower() != ".json" or not report.parent.is_dir() or report.exists():
        return 2
    records = []
    for path in inputs:
        try:
            record = {"name": path.name, "ok": True, **inspect_input(path)}
        except Exception as error:
            record = {"name": path.name, "ok": False, "errorType": type(error).__name__}
        records.append(record)
    ok = all(item["ok"] for item in records)
    with report.open("x", encoding="utf-8") as stream:
        json.dump({"application": "WYLAS Terrain Vision", "ok": ok, "files": records}, stream,
                  ensure_ascii=False, allow_nan=False, indent=2)
    return 0 if ok else 1