"""Review a prepared dataset before fitting. Keep the slices in the private root.

Warnings prompt visual inspection. Thin objects and deep concavities can be
intentional, and three midplanes can miss a cavity. No object is excluded here.
"""

import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from moe_sdf import data, geometry, protocol, worker


def inspect_reference(mesh, grid):
    """Measure thin walls and outside points hidden in all 14 probe directions."""
    axis = np.linspace(-1, 1, 257)
    u, v = np.meshgrid(axis, axis)
    zero = np.zeros_like(u)
    planes = [(u, v, zero), (u, zero, v), (zero, u, v)]
    slices = np.vstack([np.stack(p, axis=-1).reshape(-1, 3) for p in planes])
    probes = np.random.default_rng(42).uniform(*mesh.bounds, size=(65536, 3))
    sdf = geometry.signed_distance(np.vstack((probes, slices)), mesh)
    outside = probes[sdf[: len(probes)] > 0]
    hidden = int((~geometry._visible(mesh, outside)).sum()) if len(outside) else 0
    inside = len(probes) - len(outside)
    ratio = hidden / max(inside, 1)
    cell = 2 / (grid - 1)
    thickness = float(2 * mesh.volume / mesh.area / cell)
    warnings = []
    if thickness < 3:
        warnings.append("thin walls")
    if ratio > 0.25:
        warnings.append("possible hollow interior")
    metrics = dict(
        volume=float(mesh.volume),
        area=float(mesh.area),
        thickness_cells=thickness,
        hidden_outside_to_inside=ratio,
        warnings=warnings,
    )
    return metrics, sdf[len(probes) :].reshape(3, len(axis), len(axis)) < 0


def save_slices(path, title, images):
    fig = Figure(figsize=(10, 4), layout="constrained")
    fig.suptitle(title + "   /   Dark regions are inside")
    for ax, image, axes in zip(fig.subplots(1, 3), images, ("xy", "xz", "yz")):
        ax.imshow(
            image,
            origin="lower",
            cmap="Blues",
            vmin=0,
            vmax=1,
            extent=(-1, 1, -1, 1),
            interpolation="nearest",
        )
        ax.set(xlabel=axes[0], ylabel=axes[1])
    fig.savefig(path, dpi=140)


def inspect(root, dataset):
    source = root / "manifests" / (dataset + ".json")
    if not source.is_file():
        raise ValueError("Run prepare for this root and dataset first.")
    manifest = worker.unseal(protocol.read_json(source))
    entries = manifest["entries"]
    worker.check_manifest(entries)
    if manifest["dataset"] != dataset or entries[0]["dataset"] != dataset:
        raise ValueError("Unexpected dataset in manifest")
    dest = root / "qc" / (dataset + "-inspection")
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in entries:
        mesh, ref_hash, info, _ = data._reference(entry, root)
        metrics, images = inspect_reference(mesh, info["grid"])
        name = entry["object_id"]
        label = entry.get("label", name)
        save_slices(dest / (name + ".png"), label + "   /   " + info["route"], images)
        rows.append(
            dict(
                object_id=name, label=label, reference_hash=ref_hash, route=info["route"], **metrics
            )
        )
        print(label, ", ".join(metrics["warnings"]) or "no flags", flush=True)
    excluded = [dict(object_id=e["object_id"], reason=e["reason"]) for e in entries[0]["excluded"]]
    protocol.write_json(dest / "summary.json", dict(included=rows, excluded=excluded))
    print(f"Review all {len(rows)} images and {len(excluded)} exclusions in {dest} before fitting.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=protocol.DATASETS, required=True)
    args = parser.parse_args()
    inspect(args.root, args.dataset)
