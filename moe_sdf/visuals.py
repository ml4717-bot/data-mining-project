"""Create matched views of a preselected object from local, private results."""

import igl
import numpy as np
import trimesh
from . import data
from .protocol import LABELS, METHODS
from .worker import collect, object_folder
from .sampling import anchors
from .analysis import _plot, save


def _camera():
    view = np.array([0.72, -0.85, 0.65])
    view /= np.linalg.norm(view)
    right = np.cross([0, 0, 1], view)
    right /= np.linalg.norm(right)
    return np.array([right, np.cross(view, right), view])


def shaded(mesh, extent, size=360):
    """Orthographic first-hit view with fixed lighting, flat face normals and scale."""
    right, up, view = _camera()
    h = np.linspace(-extent, extent, size)
    x, y = np.meshgrid(h, -h)
    origin = 3 * view + x.reshape(-1, 1) * right + y.reshape(-1, 1) * up
    vertices = np.ascontiguousarray(mesh.vertices, np.float64)
    faces = np.ascontiguousarray(mesh.faces, np.int64)
    tree = igl.AABB()
    tree.init(vertices, faces)
    ids, _, _ = tree.intersect_ray_first(vertices, faces, origin, np.tile(-view, (len(origin), 1)))
    hit = ids >= 0
    normals = mesh.face_normals[ids[hit]]
    normals[normals @ view < 0] *= -1
    light = view + 0.65 * up - 0.45 * right
    brightness = np.clip(normals @ (light / np.linalg.norm(light)), 0, 1)
    color = np.ones((len(ids), 3))
    color[hit] = [0.04, 0.17, 0.27] + brightness[:, None] * [0.31, 0.54, 0.56]
    return color.reshape(size, size, 3)


def panel(reference, predictions, path, quick=False):
    """Keep the same camera and crop for every reconstruction including outliers."""
    plt = _plot()
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    items = [("Reference", reference, None)]
    for method in METHODS:
        mesh, score = predictions[method]
        items.append((method + " · " + LABELS[method], mesh, score))
    extent = max(
        1.0,
        1.05
        * max(
            np.abs(mesh.vertices @ _camera()[:2].T).max()
            for _, mesh, _ in items
            if mesh is not None
        ),
    )
    for ax, (name, mesh, score) in zip(axes.flat, items):
        ax.set_axis_off()
        if mesh is not None:
            ax.imshow(shaded(mesh, extent))
        else:
            ax.text(
                0.5,
                0.5,
                "No zero surface" if score is not None else "Fit failed",
                transform=ax.transAxes,
                ha="center",
            )
        ax.set_title(name, fontsize=11, color="#143750", fontweight="bold")
        if score is not None:
            ax.text(
                0.5,
                0.01,
                f"Band MAE  {score:.3g}",
                transform=ax.transAxes,
                ha="center",
                fontsize=9,
                color="#143750",
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
            )
    save(fig, path, quick)


def draw_anchors(ax, mesh, title, mark):
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=26, azim=-43)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)
    points = trimesh.sample.sample_surface(mesh, 25000, seed=103)[0]
    ax.scatter(*points.T, c="#508bab", s=0.24, alpha=0.12, rasterized=True)
    ax.scatter(*mark.T, c="#ad3b1c", s=2, alpha=0.75)


def render(root, entry, quick, dest):
    folder = root / ("quick" if quick else "study")
    if (folder / "objects").exists():
        folder = object_folder(folder, entry)
    _, rows, _ = collect([folder / "exchange"], quick)
    obj = entry["object_id"]
    ds = entry["dataset"]
    rr = {
        r["method"]: r
        for r in rows
        if r["dataset"] == ds and r["object_id"] == obj and r["stage"] == 1
    }
    if set(rr) != set(METHODS):
        raise ValueError("Need all five seed-0 receipts for the first manifest object")
    sample = data.build(entry, root, quick=quick)
    if any(r["split_hash"] != sample["split_hash"] for r in rr.values()):
        raise ValueError("Visual reference does not match the fitted object")
    plt = _plot()
    dest.mkdir(exist_ok=True, parents=True)
    predictions = {}
    for method, row in rr.items():
        mesh = None
        if row.get("surface_status") == "ok":
            mesh = trimesh.load(folder / "private" / row["key"] / "surface.ply", process=False)
        predictions[method] = (mesh, row.get("band_mae"))
    panel(sample["mesh"], predictions, dest / f"{ds}_reconstructions.png", quick)
    fig = plt.figure(figsize=(8, 4))
    for j, name in enumerate(["FPS", "Area-uniform random"], 1):
        p, _, _ = anchors(sample, 1024, 0, random=j == 2)
        draw_anchors(fig.add_subplot(1, 2, j, projection="3d"), sample["mesh"], name, p)
    save(fig, dest / f"{ds}_anchors.png", quick)
    return dict(dataset=ds, object_id=obj, output=str(dest))
