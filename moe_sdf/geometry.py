"""Normalize once and validate an exterior shared by every method.

Quality thresholds reflect measured geometric distortion on sample meshes.
The one-cell shell itself induces about a cell of error.
Measure both directions. For the exterior target, a partition inside a
closed object need not appear in the reconstruction. Check the visible source
separately and protect protrusions as well as the repaired surface.
"""

import igl
import numpy as np
import trimesh
from igl.copyleft.cgal import remesh_self_intersections
from scipy.ndimage import binary_fill_holes
from skimage.measure import marching_cubes

GRID = 256
CHECKS = 4096
OFFSET = 0.001
MIN_PASS = 0.99


class InvalidGeometry(ValueError):
    def __init__(self, message, geometry=None):
        super().__init__(message)
        self.geometry = geometry or {}


def surface(mesh, n, seed):
    points, ids = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return points.astype(np.float32), np.asarray(mesh.face_normals[ids], np.float32)


def _arrays(mesh):
    return np.ascontiguousarray(mesh.vertices, np.float64), np.ascontiguousarray(
        mesh.faces, np.int64
    )


def signed_distance(points, mesh):
    """Exact triangle distances, signed by pseudonormals on an oriented solid."""
    values = igl.signed_distance(
        np.ascontiguousarray(points, np.float64),
        *_arrays(mesh),
        sign_type=igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL,
    )[0]
    if not np.isfinite(values).all():
        raise InvalidGeometry("nonfinite distances")
    return values.astype(np.float32)


def unsigned_distance(points, mesh):
    sq = igl.point_mesh_squared_distance(np.ascontiguousarray(points, np.float64), *_arrays(mesh))[
        0
    ]
    return np.sqrt(np.maximum(sq, 0))


def _normalize(mesh):
    v, f = _arrays(mesh)
    if not len(v) or not len(f) or not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise InvalidGeometry("invalid mesh arrays")
    center = (v.min(0) + v.max(0)) / 2
    radius = np.linalg.norm(v - center, axis=1).max()
    if not np.isfinite(radius) or radius <= 0:
        raise InvalidGeometry("invalid bounding sphere")
    scale = 0.9 / radius
    m = trimesh.Trimesh((v - center) * scale, f.copy(), process=False)
    keep = m.nondegenerate_faces(height=1e-12)
    if not keep.any():
        raise InvalidGeometry("no valid triangles")
    m.update_faces(keep)
    m.remove_unreferenced_vertices()
    if m.is_watertight and m.volume < 0:
        m.invert()
    return m, dict(center=center.tolist(), scale=float(scale), degenerate=int((~keep).sum()))


def repair(mesh, grid=GRID):
    """Sub-cell interpolation on unsigned distance minus one grid spacing."""
    v, f = _arrays(mesh)
    tree = igl.AABB()
    tree.init(v, f)
    axis = np.linspace(-1, 1, grid)
    cell = 2 / (grid - 1)
    field = np.empty((grid,) * 3, np.float32)
    for i in range(0, grid, 16):
        slab = field[i : i + 16]
        pts = np.stack(np.meshgrid(axis[i : i + 16], axis, axis, indexing="ij"), -1)
        sq = tree.squared_distance(v, f, pts.reshape(-1, 3))[0]
        slab[:] = np.sqrt(np.maximum(sq, 0)).reshape(slab.shape) - cell
    shell = field <= 0
    field[binary_fill_holes(shell) & ~shell] = -cell
    vertices, faces, _, _ = marching_cubes(field, 0, spacing=(cell,) * 3, allow_degenerate=False)
    out = trimesh.Trimesh(vertices.astype(np.float64) - 1, faces, process=False)
    if out.volume < 0:
        out.invert()
    return out


def _quality(mesh, check_intersections=True):
    v, f = _arrays(mesh)
    volume = float(mesh.volume) if mesh.is_watertight else None
    info = dict(
        components=int(mesh.body_count),
        faces=len(f),
        volume=volume,
        watertight=bool(mesh.is_watertight),
        oriented=bool(mesh.is_winding_consistent),
        vertex_manifold=bool(igl.is_vertex_manifold(f).all()),
    )
    info["valid"] = False
    if (
        not mesh.is_watertight
        or not mesh.is_volume
        or not info["vertex_manifold"]
        or np.any(mesh.area_faces <= 0)
    ):
        return info
    if check_intersections:
        info["self_intersection"] = bool(
            len(remesh_self_intersections(v, f, detect_only=True, first_only=True)[2])
        )
        if info["self_intersection"]:
            return info
    # Include a representative from every disconnected component to catch
    # tiny buried shells which area sampling alone could miss.
    x, n = surface(mesh, CHECKS, 910)
    if info["components"] > 1:
        parts = trimesh.graph.connected_components(
            mesh.face_adjacency, nodes=np.arange(len(f)), engine="scipy"
        )
        # A cavity shell can pass both offset tests while facing into the
        # cavity. Check the oriented volume of each closed shell separately.
        a, b, c = v[f].transpose(1, 0, 2)
        six_volume = np.einsum("ij,ij->i", a, np.cross(b, c))
        info["inward_components"] = sum(int(six_volume[p].sum() <= 0) for p in parts)
        if info["inward_components"]:
            return info
        ids = [part[mesh.area_faces[part].argmax()] for part in parts]
        x = np.vstack((x, mesh.triangles_center[ids]))
        n = np.vstack((n, mesh.face_normals[ids]))
    probes = np.vstack((x - OFFSET * n, x + OFFSET * n, [[1.0, 1.0, 1.0]]))
    w = igl.fast_winding_number(v, f, probes)
    inside, outside = np.split(w[:-1], 2)
    passed = (inside > 0.5) & (inside < 1.5) & (np.abs(outside) < 0.5)
    info["offset_pass"] = float(passed[:CHECKS].mean())
    info["valid"] = bool(
        abs(w[-1]) < 0.5 and passed[CHECKS:].all() and info["offset_pass"] >= MIN_PASS
    )
    return info


def _distances(d):
    return dict(mean=float(d.mean()), p95=float(np.quantile(d, 0.95)))


def _visible(source, points):
    """Estimate outside visibility from six axes and eight diagonal directions.

    The small forward step avoids counting the incident face. Visibility is a
    sampled diagnostic, so retain both unfiltered distances in the receipt.
    """
    v, f = _arrays(source)
    tree = igl.AABB()
    tree.init(v, f)
    directions = np.vstack(
        [
            np.eye(3),
            -np.eye(3),
            np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) / np.sqrt(3),
        ]
    )
    shown = np.zeros(len(points), bool)
    for direction in directions:
        remaining = np.flatnonzero(~shown)
        if not len(remaining):
            break
        rays = np.tile(direction, (len(remaining), 1))
        ids, _, _ = tree.intersect_ray_first(v, f, points[remaining] + 1e-6 * rays, rays)
        shown[remaining[ids < 0]] = True
    return shown


def _check_displacement(source, ref, info, grid):
    cell = 2 / (grid - 1)
    pts = surface(source, CHECKS, 911)[0].astype(np.float64)
    back = unsigned_distance(surface(ref, CHECKS, 912)[0], source)
    info["reference_to_source"] = _distances(back)
    info["reverse_max"] = float(
        max(
            back.max(),
            (ref.bounds[1] - source.bounds[1]).max(),
            (source.bounds[0] - ref.bounds[0]).max(),
        )
    )
    if source is ref:
        front = unsigned_distance(pts, ref)
        visible = np.ones(len(pts), bool)
        outside = 0.0
    else:
        signed = signed_distance(pts, ref)
        front = np.abs(signed)
        visible = _visible(source, pts)
        # Guard a missing wing even when it is under 5% of the surface.
        outside = float(
            max(
                0.0,
                signed.max(),
                (ref.bounds[0] - source.bounds[0]).max(),
                (source.bounds[1] - ref.bounds[1]).max(),
            )
        )
    info["source_to_reference"] = _distances(front)
    info["outside_max"] = outside
    info["visible_fraction"] = float(visible.mean())
    if not visible.any():
        raise InvalidGeometry("cannot establish exterior coverage", info)
    info["visible_to_reference"] = _distances(front[visible])
    if info["reverse_max"] > 4 * cell:
        raise InvalidGeometry("excessive reverse displacement", info)
    if outside > 4 * cell:
        raise InvalidGeometry("excessive outward displacement", info)
    for key in ("reference_to_source", "visible_to_reference"):
        d = info[key]
        if not (d["mean"] <= 2 * cell and d["p95"] <= 4 * cell):
            raise InvalidGeometry("excessive " + key + " displacement", info)


def reference(mesh, flagged=False, grid=GRID):
    source, info = _normalize(mesh)
    info.update(source=_quality(source, not flagged), flagged=bool(flagged), grid=grid)
    needs_repair = flagged or info["degenerate"] > 0 or not info["source"]["valid"]
    ref = repair(source, grid) if needs_repair else source
    info["route"] = "shell" if needs_repair else "original"
    info["reference"] = _quality(ref, False) if needs_repair else info["source"]
    if not info["reference"]["valid"]:
        raise InvalidGeometry("reference failed topology or sign checks", info)
    _check_displacement(source, ref, info, grid)
    return ref, info
