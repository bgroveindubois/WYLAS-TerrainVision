"""LandXML 1.2 export of the final breakline-constrained terrain surface."""

from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import XMLGenerator

import numpy as np

from geo_io import LANDXML_NS, LANDXML_UNITS, _horizontal, _tagged_output_crs
from project_data import UNITS


_BATCH = 32_768


def terrain_landxml_units(frame):
    """Read the export frame and require the single linear LandXML unit."""
    horizontal, vertical = frame.output_units
    if horizontal not in LANDXML_UNITS or vertical not in LANDXML_UNITS:
        raise ValueError("LandXML terrain surfaces require projected or local linear coordinates.")
    _tagged_output_crs(frame)
    return horizontal, horizontal


def _coordinate_system(crs, mixed_units):
    if crs is None:
        return {}
    horizontal = _horizontal(crs)
    tagged = horizontal if mixed_units else crs
    details = dict(name=tagged.name, desc=tagged.name, ogcWktCode=tagged.to_wkt(),
                   horizontalCoordinateSystemName=horizontal.name)
    authority = tagged.to_authority()
    if authority and authority[0] == "EPSG":
        details["epsgCode"] = authority[1]
    if horizontal.datum:
        details["horizontalDatum"] = horizontal.datum.name
    vertical = next((axis for axis in crs.sub_crs_list if axis.is_vertical), None)
    if vertical is not None and vertical.datum:
        details["verticalDatum"] = vertical.datum.name
    return details


def write_terrain_landxml(path, mesh, frame, project_name, *, check_cancel=None):
    """Stream a prepared metric TIN to a caller-staged LandXML file."""
    horizontal, vertical = frame.output_units
    units = terrain_landxml_units(frame)
    crs = _coordinate_system(_tagged_output_crs(frame), horizontal != vertical)
    path = Path(path)
    if path.suffix.lower() != ".xml":
        raise ValueError("Choose a .xml file for the LandXML terrain surface.")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
        raise ValueError("LandXML requires at least three TIN vertices.")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("LandXML requires triangles with valid TIN vertex indices.")

    now = datetime.now()
    description = crs.get("name", "")
    project_name = str(project_name).strip() or "Untitled"
    z_conversion = UNITS[vertical] / UNITS[horizontal]
    if check_cancel is not None:
        check_cancel()
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        xml = XMLGenerator(stream, encoding="utf-8")
        xml.startDocument()
        xml.startElement("LandXML", dict(xmlns=LANDXML_NS, version="1.2", language="English", readOnly="false",
                                         date=now.date().isoformat(), time=now.time().isoformat(timespec="seconds"),
                                         **{"xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
                                            "xsi:schemaLocation": f"{LANDXML_NS} {LANDXML_NS}/LandXML-1.2.xsd"}))
        stream.write("\n")

        def empty_element(name, attributes):
            xml.startElement(name, attributes)
            xml.endElement(name)

        xml.startElement("Units", {})
        if horizontal == "meter":
            empty_element("Metric", dict(linearUnit="meter", areaUnit="squareMeter", volumeUnit="cubicMeter",
                                         temperatureUnit="celsius", pressureUnit="HPA", elevationUnit="meter"))
        else:
            empty_element("Imperial", dict(linearUnit=LANDXML_UNITS[horizontal], areaUnit="squareFoot",
                                           volumeUnit="cubicYard", temperatureUnit="fahrenheit", pressureUnit="inchHG",
                                           elevationUnit="feet"))
        xml.endElement("Units")
        stream.write("\n")
        if crs:
            empty_element("CoordinateSystem", crs)
            stream.write("\n")
        empty_element("Project", {"name": project_name})
        empty_element("Application", {"name": "WYLAS Terrain Vision"})
        stream.write("\n")
        xml.startElement("Surfaces", {})
        xml.startElement("Surface", {"name": f"{project_name} TIN"})
        xml.startElement("Definition", {"surfType": "TIN"})
        xml.startElement("Pnts", {})
        stream.write("\n")
        for first in range(0, len(vertices), _BATCH):
            if check_cancel is not None:
                check_cancel()
            block = frame.to_output(frame.from_metric(vertices[first:first + _BATCH]))
            block[:, 2] *= z_conversion
            if not np.isfinite(block).all():
                raise ValueError("The selected LandXML export frame produced nonfinite terrain vertices.")
            stream.writelines(f'<P id="{number}">{y:.17g} {x:.17g} {z:.17g}</P>\n'
                              for number, (x, y, z) in enumerate(block, start=first + 1))
        xml.endElement("Pnts")
        xml.startElement("Faces", {})
        stream.write("\n")
        for first in range(0, len(faces), _BATCH):
            if check_cancel is not None:
                check_cancel()
            rows = faces[first:first + _BATCH].astype(np.int64, copy=False) + 1
            stream.writelines(f"<F>{a} {b} {c}</F>\n" for a, b, c in rows)
        for name in ("Faces", "Definition", "Surface", "Surfaces", "LandXML"):
            xml.endElement(name)
        stream.write("\n")
        xml.endDocument()
    if check_cancel is not None:
        check_cancel()
    return dict(landxml_units=units, landxml_crs=description, vertex_count=len(vertices))
