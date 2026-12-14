"""Source receipts, reference construction, and reproducible disjoint sample pools.

Keep the root private. Only the public Thingi10K loader downloads anything.
Put previously retrieved files in raw/thingi10k/<file_id>.stl under the root.
"""

from __future__ import annotations

import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile
from importlib.metadata import version

import numpy as np
import trimesh

from . import geometry
from .protocol import atomic, digest, encode, read_json, write_json

THINGI = "https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/main/raw_meshes/"
SIZES = (200000, 400000, 100000, 100000, 100000, 30000)
QUICK = (8192, 6144, 2048, 4096, 4096, 2048)
SEEDS = dict(
    candidate=110,
    train_surface=111,
    train_noise=112,
    train_uniform=113,
    test_surface=114,
    test_noise=115,
    test_uniform=116,
    evaluation=117,
)


def _hash(arrays):
    h = sha256()
    for name, a in sorted(arrays.items()):
        h.update(encode([name, str(a.dtype), a.shape]))
        h.update(np.ascontiguousarray(a).data)
    return h.hexdigest()


def _triangles(mesh):
    return dict(v=np.asarray(mesh.vertices), f=np.asarray(mesh.faces))


def _demo(name):
    if name == "torus":
        return trimesh.creation.torus(0.62, 0.2, major_sections=64, minor_sections=32)
    if name == "sheet":
        return trimesh.Trimesh(
            [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [2, 3, 0]], process=False
        )
    raise ValueError("unknown procedural example")


def _source(entry, root):
    if entry["dataset"] == "demo":
        mesh = _demo(entry["object_id"])
        receipt = _hash(_triangles(mesh))
    else:
        if entry["dataset"] in ("thingi10k", "shapenet"):
            suffix = ".stl" if entry["dataset"] == "thingi10k" else ".obj"
            if entry["path"] != f"raw/{entry['dataset']}/{entry['object_id']}{suffix}":
                raise ValueError("object ID and source path disagree")
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or path.suffix not in (".stl", ".obj"):
            raise ValueError("invalid source path")
        raw = path.read_bytes()
        receipt = sha256(raw).hexdigest()
        mesh = None
    if receipt != entry["source_hash"]:
        raise ValueError("source hash mismatch")
    if mesh is not None:
        return mesh
    try:
        # Parse geometry only. Never resolve materials or textures from a ZIP.
        mesh = trimesh.load(
            BytesIO(raw),
            file_type=path.suffix[1:],
            force="mesh",
            process=True,
            skip_materials=True,
            maintain_order=True,
        )
    except (ValueError, TypeError, IndexError, KeyError) as exc:
        raise geometry.InvalidGeometry("unreadable mesh") from exc
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise geometry.InvalidGeometry("empty mesh")
    if "faces" in entry and len(mesh.faces) != int(entry["faces"]):
        raise geometry.InvalidGeometry("source triangle count mismatch")
    return mesh


def _reference(entry, root):
    mesh = _source(entry, root)
    config = dict(
        source=entry["source_hash"],
        flagged=bool(entry.get("flagged")),
        code=sha256(Path(geometry.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest(),
        dependencies={
            n: version(n) for n in ("trimesh", "libigl", "scipy", "scikit-image", "numpy")
        },
        grid=geometry.GRID,
    )
    key = digest(config)
    path = root / "cache" / ("reference-" + key + ".npz")
    rejected = path.with_suffix(".rejected.json")
    if rejected.exists():
        result = read_json(rejected)
        if result["receipt"] != digest([key, result["reason"], result["geometry"]]):
            raise ValueError("exclusion cache mismatch")
        raise geometry.InvalidGeometry(result["reason"], result["geometry"])
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in ("v", "f")}
            info = json.loads(str(z["info"]))
            ref_hash = _hash(arrays)
            if str(z["receipt"]) != digest([key, ref_hash, info]):
                raise ValueError("reference cache mismatch")
        ref = trimesh.Trimesh(arrays["v"], arrays["f"], process=False)
    else:
        try:
            ref, info = geometry.reference(mesh, config["flagged"])
        except geometry.InvalidGeometry as exc:
            write_json(
                rejected,
                dict(
                    reason=str(exc),
                    geometry=exc.geometry,
                    receipt=digest([key, str(exc), exc.geometry]),
                ),
            )
            raise
        arrays = _triangles(ref)
        ref_hash = _hash(arrays)
        atomic(
            path,
            lambda f: np.savez(
                f, **arrays, info=encode(info).decode(), receipt=digest([key, ref_hash, info])
            ),
        )
    if entry.get("reference_hash", ref_hash) != ref_hash:
        raise ValueError("reference hash differs from manifest")
    return ref, ref_hash, info, key


def _thingi(row, root):
    entry = dict(row)
    name = entry["object_id"] + ".stl"
    entry.update(
        dataset="thingi10k",
        source=THINGI + name,
        path="raw/thingi10k/" + name,
        flagged=row["flagged"] == "1",
    )
    path = root / entry["path"]
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(entry["source"], timeout=45) as stream:
            raw = stream.read()
    entry["source_hash"] = sha256(raw).hexdigest()
    expected = entry.pop("sha256")
    if expected and expected != entry["source_hash"]:
        raise ValueError("Thingi10K receipt mismatch for " + name)
    if not path.exists():
        atomic(path, lambda f: f.write(raw))
    return entry


def _airplanes(z, limit):
    """Validate the entire fixed list even when running only a prefix."""
    with Path(__file__).with_name("airplanes.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [r["label"] for r in rows] != [f"shapenet_{i}" for i in range(10)] or len(
        {r["object_id"] for r in rows}
    ) != 10:
        raise ValueError("expected ten unique airplane labels and IDs")
    members = z.namelist()
    if len(members) != len(set(members)):
        raise ValueError("archive paths must be unique")
    available = set(members)
    for row in rows:
        name = row["object_id"]
        row["member"] = f"02691156/{name}/models/model_normalized.obj"
        if not re.fullmatch(r"[a-f0-9]{31,32}", name) or row["member"] not in available:
            raise ValueError("missing required airplane " + row["label"] + " (" + name + ")")
    for j in (0, 2, 4, 6, 8, 1, 3, 5, 7, 9)[:limit]:
        name = rows[j]["object_id"]
        yield dict(
            **rows[j],
            dataset="shapenet",
            parent_id=name,
            category="02691156",
            license="ShapeNetCore terms",
            archive_release=2,
            source="ShapeNetCore/02691156.zip",
            path=f"raw/shapenet/{name}.obj",
        )


def prepare(dataset: str, root: Path, limit: int, archive: Path | None = None):
    """Enroll before fitting. A failed model never changes the manifest."""
    root = Path(root)
    if dataset not in ("demo", "thingi10k", "shapenet") or not 1 <= limit <= 10:
        raise ValueError("unknown dataset or limit outside 1..10")
    entries, excluded = [], []

    def enroll(entry):
        try:
            _, ref_hash, info, _ = _reference(entry, root)
        except geometry.InvalidGeometry as exc:
            excluded.append(dict(**entry, reason=str(exc), geometry=exc.geometry))
            return False
        entries.append(dict(**entry, reference_hash=ref_hash, geometry=info))
        return True

    if dataset == "demo":
        for name in ("torus", "sheet")[:limit]:
            enroll(
                dict(
                    dataset=dataset,
                    object_id=name,
                    parent_id=name,
                    source="procedural",
                    source_hash=_hash(_triangles(_demo(name))),
                    path="",
                    license="procedural",
                )
            )
    elif dataset == "shapenet":
        if archive is None:
            raise ValueError("provide an authorized local 02691156.zip")
        with ZipFile(archive) as z:
            for entry in _airplanes(z, limit):
                raw = z.read(entry["member"])
                entry["source_hash"] = sha256(raw).hexdigest()
                path = root / entry["path"]
                if path.exists() and path.read_bytes() != raw:
                    raise ValueError("local airplane file differs from archive")
                if not path.exists():
                    atomic(path, lambda f: f.write(raw))
                enroll(entry)
    else:
        with Path(__file__).with_name("thingi.csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(set(r["parent_id"] for r in rows)) != len(rows):
            raise ValueError("duplicate Thingi10K parent")
        reserves = iter(rows[10:])
        for original in rows[:limit]:
            row = original
            while row:
                try:
                    entry = _thingi(row, root)
                except OSError as exc:
                    excluded.append(dict(**row, reason=type(exc).__name__))
                else:
                    if enroll(dict(**entry, slot_for=original["object_id"])):
                        break
                row = next(reserves, None)
    write_json(root / "qc" / (dataset + ".json"), dict(included=entries, excluded=excluded))
    return [dict(**entry, excluded=excluded) for entry in entries]


def _samples(mesh, sizes):
    candidates, nt, ut, ne, ue, ns = sizes
    out = {}
    out["surf_x"], out["surf_n"] = geometry.surface(mesh, candidates, SEEDS["candidate"])
    out["test_surf_x"], out["test_surf_n"] = geometry.surface(mesh, ns, SEEDS["evaluation"])
    groups = []
    for prefix, n, u in (("train", nt, ut), ("test", ne, ue)):
        centers, _ = geometry.surface(mesh, n, SEEDS[prefix + "_surface"])
        noise = np.random.default_rng(SEEDS[prefix + "_noise"]).normal(size=(n, 3))
        noise[::2] *= 0.015
        noise[1::2] *= 0.05
        uniform = np.random.default_rng(SEEDS[prefix + "_uniform"]).uniform(-1, 1, (u, 3))
        groups.extend(((centers + noise).astype(np.float32), uniform.astype(np.float32)))
    out["train_x"] = np.concatenate(groups[:2])
    out["test_near_x"], out["test_unif_x"] = groups[2:]
    # Construct the libigl distance tree only once per split bundle.
    labels = geometry.signed_distance(np.concatenate(groups), mesh)
    out["train_y"], out["test_near_y"], out["test_unif_y"] = np.split(
        labels, [nt + ut, nt + ut + ne]
    )
    return out


def build(entry: dict, root: Path, quick: bool = False):
    root = Path(root)
    mesh, ref_hash, info, config = _reference(entry, root)
    sizes = QUICK if quick else SIZES
    key = digest([config, ref_hash, sizes, SEEDS, np.__version__])
    path = root / "cache" / ("samples-" + key + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "receipt"}
            split = _hash(arrays)
            if str(z["receipt"]) != digest([key, split]):
                raise ValueError("sample cache mismatch")
    else:
        arrays = _samples(mesh, sizes)
        split = _hash(arrays)
        atomic(path, lambda f: np.savez(f, **arrays, receipt=digest([key, split])))
    if entry.get("split_hash", split) != split:
        raise ValueError("sample hash differs from manifest")
    return dict(
        **arrays,
        name=entry["object_id"],
        mesh=mesh,
        geometry=info,
        reference_hash=ref_hash,
        split_hash=split,
    )
