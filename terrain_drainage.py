"""Condition small depressions using a local rolling sphere and TIN spill paths."""

from dataclasses import dataclass, replace
from functools import lru_cache
from heapq import heapify, heappop, heappush
from math import hypot, isfinite

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import shapely

from terrain_breakline_clearance import outside_breakline_clearance
from topo_tin import TinMesh, _XY_EPSILON


DEFAULT_DRAINAGE_RADIUS_M = 6.75 * .3048
DEFAULT_DRAINAGE_MAX_RAISE_M = .1 * .3048
_Z_EPSILON = 1e-8
_DRAINAGE_ROUTES = 2_048


@dataclass(frozen=True)
class DrainageResult:
    mesh: TinMesh
    raised_count: int = 0
    conditioned_basins: int = 0
    preserved_basins: int = 0
    max_raise_m: float = 0.
    routes: tuple = ()


def validate_drainage(radius_m, max_raise_m):
    """A zero radius disables conditioning. Otherwise require a finite lift cap."""
    try:
        radius_m, max_raise_m = float(radius_m), float(max_raise_m)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Drainage needs a nonnegative sphere radius and a positive maximum rise.") from error
    if not isfinite(radius_m) or radius_m < 0. or not isfinite(max_raise_m) or max_raise_m <= 0.:
        raise ValueError("Drainage needs a nonnegative sphere radius and a positive maximum rise.")
    return radius_m, max_raise_m


def _edge_graph(mesh):
    sides = mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    first, second = edges.T
    length = np.linalg.norm(mesh.vertices[first, :2] - mesh.vertices[second, :2], axis=1)
    graph = csr_matrix((np.tile(length, 2), (np.r_[first, second], np.r_[second, first])),
                       shape=(len(mesh.vertices),) * 2)
    return graph, np.unique(edges[counts == 1])


def _outlet_vertices(mesh, boundary, check_cancel):
    """Find exterior outlets while holding interior coverage holes fixed."""
    from terrain_site_tin import tin_coverage

    footprint = tin_coverage(mesh, check_cancel=check_cancel)
    rings = shapely.get_exterior_ring(shapely.get_parts(footprint))
    outer_xy = shapely.get_coordinates(rings)
    coords = {(x, y) for x, y in outer_xy}
    return np.asarray([row for row in boundary if tuple(mesh.vertices[row, :2]) in coords], dtype=np.intp)


def _spill_paths(z, graph, outlets, check_cancel, progress=None):
    """Propagate the lowest reachable spill elevation along actual TIN edges."""
    level = np.full(len(z), np.inf)
    level[outlets] = z[outlets]
    parent = np.full(len(z), -1, dtype=np.intp)
    order = np.full(len(z), -1, dtype=np.intp)
    pending = [(float(z[row]), int(row)) for row in outlets]
    heapify(pending)
    count = 0
    columns, offsets = graph.indices, graph.indptr
    while pending:
        cost, row = heappop(pending)
        if cost != level[row]:
            continue
        if count % 16_384 == 0:
            if check_cancel is not None:
                check_cancel()
            if progress is not None:
                progress(count / len(z))
        order[row] = count
        count += 1
        for next_row in columns[offsets[row]:offsets[row + 1]]:
            proposal = max(cost, z[next_row])
            if proposal < level[next_row]:
                level[next_row] = proposal
                parent[next_row] = row
                heappush(pending, (proposal, int(next_row)))
    return level, parent, order


def _depressions(z, levels, graph):
    pits = np.flatnonzero(np.isfinite(levels) & (z < levels - _Z_EPSILON))
    if len(pits):
        count, labels = connected_components(graph[pits][:, pits], directed=False)
        order = np.argsort(labels, kind="stable")
        groups = np.bincount(labels, minlength=count)
        yield from np.split(pits[order], np.cumsum(groups[:-1]))


def _local_vertices(graph, center, radius, check_cancel=None):
    """Limit the sphere neighborhood to connected edges within a local reach."""
    reached = {center: 0.}
    todo = [(0., center)]
    visited = 0
    while todo:
        travelled, row = heappop(todo)
        if travelled != reached[row]:
            continue
        if check_cancel is not None and visited % 2_048 == 0:
            check_cancel()
        visited += 1
        start, stop = graph.indptr[row:row + 2]
        for nxt, length in zip(graph.indices[start:stop], graph.data[start:stop], strict=True):
            distance = travelled + length
            if distance <= radius and distance < reached.get(nxt, np.inf):
                reached[nxt] = distance
                heappush(todo, (distance, nxt))
    return np.fromiter(reached, dtype=np.intp, count=len(reached))


def _spherical_closing(vertices, graph, radius, check_cancel=None):
    xy, z = vertices[:, :2], vertices[:, 2]
    r2 = radius * radius

    def sagitta(dist2):
        return dist2 / (radius + np.sqrt(np.maximum(0., r2 - dist2)))

    @lru_cache(maxsize=2048)
    def dilate(center):
        # Allow tangency between surveyed vertices along the linear TIN edges.
        # The peak over each clipped edge lies at the analytic tangent.
        local = _local_vertices(graph, center, radius, check_cancel)
        edges = [(row, nxt) for row in local
                 for nxt in graph.indices[graph.indptr[row]:graph.indptr[row + 1]]]
        if not edges:
            return z[center]
        a, b = np.asarray(edges, dtype=np.intp).T
        direction = xy[b] - xy[a]
        length = np.linalg.norm(direction, axis=1)
        unit = direction / length[:, None]
        origin = xy[a] - xy[center]
        along = np.einsum("ij,ij->i", origin, unit)
        across = origin[:, 0] * unit[:, 1] - origin[:, 1] * unit[:, 0]
        sphere = np.sqrt(np.maximum(0., r2 - across**2))
        start, end = np.maximum(along, -sphere), np.minimum(along + length, sphere)
        active = (across**2 < r2) & (start <= end)
        a, b = a[active], b[active]
        if not len(a):
            return z[center]
        slope = (z[b] - z[a]) / length[active]
        tangent = sphere[active] * slope / np.hypot(1., slope)
        station = np.clip(tangent, start[active], end[active])
        heights = z[a] + slope * (station - along[active])
        return max(z[center], np.max(heights - sagitta(station**2 + across[active]**2)))

    def bridges(center, cutoff):
        local = _local_vertices(graph, center, radius, check_cancel)
        offsets = xy[local] - xy[center]
        distance2 = np.einsum("ij,ij->i", offsets, offsets)
        rise = sagitta(distance2)
        # Dilation never lowers a vertex. Only centers whose lower bound
        # reaches the cutoff can keep the sphere in contact with the pit.
        candidates = z[local] + rise <= cutoff
        return not any(dilate(row) + height <= cutoff
                       for row, height in zip(local[candidates], rise[candidates], strict=True))

    return bridges


def _escape_route(floor, level, vertices, parent, reach):
    """Follow the actual spill route down to locally reachable measured ground."""
    travelled = 0.
    spilled = False
    row = floor
    route = [row]
    while parent[row] >= 0:
        next_row = parent[row]
        travelled += hypot(*(vertices[next_row, :2] - vertices[row, :2]))
        if travelled > reach:
            return ()
        row = next_row
        route.append(row)
        height = vertices[row, 2]
        spilled |= height >= level - _Z_EPSILON
        if spilled and height < level - _Z_EPSILON:
            return route
    return ()


def _protected_rows(vertices, boundary, breaklines, fixed_xyz, check_cancel):
    fixed = np.zeros(len(vertices), dtype=bool)
    fixed[boundary] = True
    if breaklines:
        fixed |= ~outside_breakline_clearance(vertices, breaklines, 2 * _XY_EPSILON, check_cancel=check_cancel)
    if len(fixed_xyz):
        from scipy.spatial import cKDTree

        points = np.asarray(fixed_xyz, dtype=float)
        if points.ndim != 2 or points.shape[1] not in (2, 3) or not np.isfinite(points).all():
            raise ValueError("Protected TIN points require finite XY or XYZ coordinates.")
        distance, _ = cKDTree(points[:, :2]).query(vertices[:, :2], distance_upper_bound=2 * _XY_EPSILON)
        fixed |= np.isfinite(distance)
    return fixed


def condition_tin_drainage(mesh, radius_m, *, max_raise_m=DEFAULT_DRAINAGE_MAX_RAISE_M,
                           breaklines=(), fixed_xyz=(), eligible_vertices=None, outlet_rows=None,
                           include_routes=False, progress=None, resources=None, check_cancel=None):
    """Raise shallow, local TIN pits with a measured spill into lower terrain.

    A discrete closing with a sphere establishes that the ball bridges the
    pit. A priority flood on the triangle edges supplies the spill elevation
    and outlet route. The rise limit is applied to the entire pit; partially
    filling a basin would just shift its depression within the same ground.
    Mesh topology, protected points and survey limits stay fixed.
    """
    radius_m, max_raise_m = validate_drainage(radius_m, max_raise_m)
    if radius_m == 0. or not len(mesh.triangles):
        return DrainageResult(mesh)
    if check_cancel is not None:
        check_cancel()
    if eligible_vertices is not None:
        eligible_vertices = np.asarray(eligible_vertices, dtype=bool)
        if eligible_vertices.shape != (len(mesh.vertices),):
            raise ValueError("Drainage selection must match the TIN vertices.")
    if resources is not None and 256 * len(mesh.vertices) + 208 * len(mesh.triangles) > resources.memory_bytes:
        raise ValueError("Drainage evaluation exceeds the terrain RAM limit. Raise the limit or use a smaller TIN.")
    if progress is not None:
        progress(.02, "Building the drainage graph on the TIN")
    graph, boundary = _edge_graph(mesh)
    outlets = (_outlet_vertices(mesh, boundary, check_cancel) if outlet_rows is None
               else np.unique(np.asarray(outlet_rows, dtype=np.intp)))
    if ((outlets < 0) | (outlets >= len(mesh.vertices))).any():
        raise ValueError("A selected drainage outlet is outside the TIN.")
    if not len(outlets):
        return DrainageResult(mesh)
    vertices = mesh.vertices
    z = vertices[:, 2]
    spill_progress = None
    if progress is not None:
        progress(.1, "Tracing actual spill paths to the outlet")
        spill_progress = lambda fraction: progress(.1 + .45 * fraction, "Tracing actual spill paths to the outlet")
    levels, parent, order = _spill_paths(z, graph, outlets, check_cancel, spill_progress)
    fixed = _protected_rows(vertices, boundary, breaklines, fixed_xyz, check_cancel)
    fixed[outlets] = True
    if eligible_vertices is not None:
        fixed |= ~eligible_vertices
    bridges = _spherical_closing(vertices, graph, radius_m, check_cancel)
    adjusted = z.copy()
    conditioned = preserved = 0
    checked = 0
    routes = []
    if progress is not None:
        pits = np.count_nonzero(np.isfinite(levels) & (z < levels - _Z_EPSILON))
        report_step = max(1, pits // 200)
        next_report = report_step
        progress(.55, "Testing shallow depressions with the rolling sphere")
    for group in _depressions(z, levels, graph):
        if check_cancel is not None:
            check_cancel()
        checked += len(group)
        if progress is not None and checked >= next_report:
            progress(.55 + .43 * checked / max(1, pits), "Testing shallow depressions with the rolling sphere")
            next_report = checked + report_step
        if eligible_vertices is not None and not eligible_vertices[group].any():
            continue
        floor = group[np.argmin(z[group])]
        level = levels[floor]
        if (fixed[group].any() or level - z[floor] > max_raise_m
                or np.linalg.norm(np.ptp(vertices[group, :2], axis=0)) >= 2 * radius_m):
            preserved += 1
            continue
        route = _escape_route(floor, level, vertices, parent, 2 * radius_m)
        if not route or not bridges(floor, z[floor] + _Z_EPSILON):
            preserved += 1
            continue
        # Resolve level ties only within the fill and its allowed rise. Keep
        # the spill and all measured outlet elevations unchanged.
        graded = {}
        for row in group[np.argsort(order[group])]:
            downstream = graded.get(parent[row], level)
            graded[row] = np.nextafter(downstream, np.inf)
        new_z = np.fromiter((graded[row] for row in group), dtype=float, count=len(group))
        adjusted[group] = new_z if (new_z - z[group] <= max_raise_m).all() else level
        conditioned += 1
        if include_routes and len(routes) < _DRAINAGE_ROUTES:
            routes.append(np.asarray(route, dtype=np.intp))
    count = int(np.count_nonzero(adjusted > z))
    if not count:
        return DrainageResult(mesh, preserved_basins=preserved)
    conditioned_xyz = vertices.copy()
    conditioned_xyz[:, 2] = adjusted
    return DrainageResult(replace(mesh, vertices=conditioned_xyz), count, conditioned, preserved,
                          float(np.max(adjusted - z)), tuple(routes))
