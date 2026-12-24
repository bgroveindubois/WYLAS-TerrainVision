"""Private training context for consciously recorded TOPO LAS observations."""

from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from pyproj.exceptions import ProjError

from feature_matcher import NEIGHBORHOOD_RADII_M, describe_neighborhood
from learning_appearance import ortho_evidence
from pix4d_photo import PHOTO_PROJECT_KEY, survey_photo_observations
from survey_keymaps import PROJECT_KEY, KeymapProfile


LEARNING_KEY = "feature_learning"
CONTEXT_VERSION = 1
NEIGHBORHOOD_RADIUS_M = NEIGHBORHOOD_RADII_M[-1]
_CAPTURE_POINT_LIMIT = 16_384
_READ_POINT_LIMIT = 65_536


def _vector(value):
    return np.asarray(value, dtype=float).tolist() if value is not None else None


def camera_context(view, *, coordinate_space="project"):
    """Record the camera independently of the rendered cloud allocation."""
    return dict(mode=view.mode, coordinate_space=coordinate_space, heading_deg=float(view.heading),
                pitch_deg=float(view.pitch), scale=float(view.scale),
                center=_vector(view.center), orbit_pivot=_vector(view.orbit_pivot),
                viewport_px=[view.width(), view.height()], point_style=getattr(view, "color_mode", view.point_style),
                shows_cloud=view.show_points)


def point_context(xyz, placement, *, camera=None):
    if xyz is None:
        return None
    evidence = deepcopy(placement) if isinstance(placement, Mapping) else ({"method": placement} if placement else {})
    location = dict(xyz=_vector(xyz), placement=evidence)
    if camera:
        location["camera"] = camera
    return location


def _cloud_members(source):
    return getattr(source, "sources", (source,))


def _signature(source, *, verify_files=False):
    members = []
    for item in sorted(_cloud_members(source), key=lambda tile: tile.dataset.id):
        dataset, frame = item.dataset, item.frame
        stamp = dataset.metadata.get("size_bytes"), dataset.metadata.get("modified_ns")
        if verify_files or None in stamp:
            stat = dataset.path.stat()
            stamp = stat.st_size, stat.st_mtime_ns
        geoid = {key: Path(value).name if key == "grid" else value for key, value in dataset.geoid.items()}
        geometry = dict(id=dataset.id, stamp=stamp, coordinate_mode=dataset.coordinate_mode, crs=dataset.effective_crs,
                        horizontal_unit=dataset.horizontal_unit, vertical_unit=dataset.vertical_unit,
                        detected_units=[dataset.metadata.get(axis) for axis in ("horizontal_unit", "vertical_unit")],
                        scales=dataset.coordinate_scales, space=dataset.space, geoid=geoid,
                        registrations=dataset.registrations, factors=item.factors.tolist(),
                        grid_ground=frame.settings.get("grid_ground"),
                        project_crs=frame.project_crs.to_wkt() if frame.project_crs else None)
        members.append(geometry)
    return sha256(json.dumps(members, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _describe(cloud, xyz, factors):
    measured = (cloud.xyz - xyz) * factors
    return describe_neighborhood(measured, np.zeros(3), cloud.channels, coverage_radius_m=NEIGHBORHOOD_RADIUS_M)


def capture_training_context(config, workspace, view, shot, standards, *, prior=None, placement=None, project=None):
    """Snapshot the active views and use a small complete cube when it covers the accepted point."""
    source = workspace.sample if workspace is not None else None
    if not config or source is None or source.dataset.kind not in {"LAS", "LAZ"}:
        return None
    # The manual survey should remain usable even if the source becomes unavailable between a pick and record.
    try:
        signature = _signature(source)
    except (OSError, TypeError, ValueError):
        signature = None
    xyz = np.asarray(shot.xyz, dtype=float)
    descriptor = None
    frame = workspace.render_results.get("top") or next(iter(workspace.render_results.values()), None)
    if frame is not None and frame._source is source:
        cloud = frame.observations
        coverage = frame.stats["cube_width_m"] / 2. - float(np.max(np.abs(frame.to_local(xyz))))
        if coverage >= NEIGHBORHOOD_RADIUS_M and cloud.count == len(cloud.xyz) <= _CAPTURE_POINT_LIMIT:
            descriptor = _describe(cloud, xyz, source.factors)
    labels = []
    mapping = KeymapProfile.from_project(project, standards).layout if project and PROJECT_KEY in project.settings else None
    for assignment in shot.feature_assignments:
        code = (standards.point_code_for(assignment.code) if assignment.point_only else None) or standards.code_for(assignment.code)
        label = dict(code=assignment.code, feature=code.code, layer=code.layer,
                     point_layer=code.point_layer or code.layer, geometry=code.geometry,
                     controls=list(assignment.controls))
        if mapping and (feature_id := mapping.feature_id(code, assignment.code)):
            label["canonical_feature_id"] = feature_id
        labels.append(label)
    if placement is None:
        placement = {key: value for key, value in shot.provenance.items() if key != LEARNING_KEY}
    initial = workspace.initial_pick or point_context(xyz, placement)
    context = dict(version=CONTEXT_VERSION, xyz=xyz.tolist(), library_id=config["library_id"], sensor=config["sensor"],
                   labels=labels, source_ids=[tile.dataset.id for tile in _cloud_members(source)], source_signature=signature,
                   coordinate_units=[source.frame.horizontal_unit, source.frame.vertical_unit],
                   initial_pick=deepcopy((prior or {}).get("initial_pick") or initial),
                   edit_initial_pick=initial if prior else None, final_pick=point_context(xyz, placement),
                   main_view=camera_context(view), topo=workspace.learning_view_context(), descriptor=descriptor,
                   appearance=ortho_evidence(workspace, xyz),
                   descriptor_status="ready" if descriptor is not None else "needs_local_read")
    if project and (manifest := project.settings.get(PHOTO_PROJECT_KEY)):
        try:
            photos = _flight_observations(project, manifest, xyz, placement)
        except (KeyError, OSError, TypeError, ValueError, RuntimeError, ProjError):
            photos = []
        if photos:
            context["flight_photo_observations"] = photos
    return context


def _flight_observations(project, manifest, xyz, placement):
    from pix4d_verification import verification_keys, verified_on_disk

    verification = manifest.get("verification", {})
    if verification and not verified_on_disk(project, manifest):
        return []
    predicted = survey_photo_observations(project, xyz)
    marks = placement.get("flight_photo_marks") or {}
    if not (verification and marks.get("applied") and marks.get("fitted_xyz") is not None
            and marks.get("calibration_id") == manifest["calibration_id"]
            and marks.get("verification_key") == verification_keys(project, manifest)[1]
            and np.allclose(marks["fitted_xyz"], xyz, atol=1e-6, rtol=0.)):
        return predicted
    from pathlib import Path

    root = Path(manifest["flights_root"])
    cameras = {camera["name"]: camera for camera in manifest["images"] if camera["path"]}
    accepted = {}
    for mark in marks["marks"]:
        camera = cameras.get(mark["image"])
        if mark.get("review") or not camera:
            continue
        filename = Path(camera["path"])
        if filename.is_absolute() or ".." in filename.parts or not (root / filename).is_file():
            continue
        accepted[camera["name"]] = dict(calibration_id=manifest["calibration_id"], image=camera["name"],
                                       image_size=[camera["width"], camera["height"]], pixel=mark["pixel"],
                                       visibility="operator marked", residual_px=mark.get("residual_px"))
    return list(accepted.values()) + [item for item in predicted if item["image"] not in accepted]


def fill_training_descriptor(context, source, cancelled=lambda: False):
    """Read a fixed physical neighborhood at the accepted position before publishing a saved example."""
    if context.get("descriptor") is not None:
        return context
    if source is None:
        return {**context, "descriptor_status": "source_unavailable"}
    signature = context.get("source_signature")
    try:
        matches = signature and signature == _signature(source, verify_files=True)
    except (OSError, TypeError, ValueError):
        matches = False
    if not matches:
        return {**context, "descriptor_status": "source_changed"}
    xyz = np.asarray(context["xyz"], dtype=float)
    cloud = source.clip(xyz, NEIGHBORHOOD_RADIUS_M, cancelled, limit=_READ_POINT_LIMIT)
    descriptor = _describe(cloud, xyz, source.factors)
    return {**context, "descriptor": descriptor,
            "descriptor_status": "ready" if descriptor is not None else "insufficient_returns"}
