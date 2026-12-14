"""Opt-in development runs. These receipts cannot enter the research tables."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import torch
from moe_sdf import data, fixture, protocol, train, worker

FILE_HASH = "77ab6ad7276efc04cbd5ac1da74ff171f4fc2789324e382e92915bca0dae2619"


def sources(root, longer):
    objects = data.prepare("demo", root, 2)
    if len(objects) != 2:
        raise ValueError("Development reference failed")
    if not longer:
        name = "100028.stl"
        if not (root / name).is_file():
            with urlopen(data.THINGI + name, timeout=45) as f:
                raw = f.read()
            if sha256(raw).hexdigest() != FILE_HASH:
                raise ValueError("Unexpected public development file")
            protocol.atomic(root / name, lambda f: f.write(raw))
        objects.append(dict(dataset="pilot", object_id="100028", path=name, source_hash=FILE_HASH))
    return objects


def pilot_identity(e, d, job, cfg, hardware):
    return dict(
        dataset=e["dataset"],
        object_id=e["object_id"],
        job=job,
        config=cfg,
        hardware=hardware,
        source_hash=e["source_hash"],
        reference_hash=d["reference_hash"],
        split_hash=d["split_hash"],
    )


def validate(root, device, longer, figures=False):
    cfg = protocol.settings(not longer)
    if not longer:
        cfg.update(steps=100, checkpoint=25)
    outcomes = []
    hardware = train.hardware(device)
    checkpoints = []
    probe = fixture.check(device)
    for e in sources(root, longer):
        d = data.build(e, root, quick=not longer)
        predictions = {}
        for j in protocol.jobs("core" if longer else "hybrid"):
            if j["seed"] != 0:
                continue
            identity = pilot_identity(e, d, j, cfg, hardware)
            key = protocol.digest(identity)
            folder = root / cfg["mode"] / key
            with worker.exclusive(folder / "lock"):
                start = perf_counter()
                done = folder / "done.json"
                if done.exists():
                    row = worker.unseal(protocol.read_json(done))
                    if any(row.get(k) != v for k, v in identity.items()):
                        raise ValueError("Unexpected development receipt")
                else:
                    result = worker.fit_one(j, d, device, cfg, folder, key)
                    row = dict(
                        **identity,
                        elapsed=perf_counter() - start,
                        **result,
                    )
                    protocol.write_json(done, worker.seal(row))
                for point in row["curve"]:
                    checkpoints.append(
                        dict(
                            object_id=e["object_id"],
                            method=j["method"],
                            k=j["k"],
                            seed=j["seed"],
                            **point,
                        )
                    )
                outcomes.append(
                    dict(
                        object_id=e["object_id"],
                        method=j["method"],
                        k=j["k"],
                        seed=j["seed"],
                        steps=cfg["steps"],
                        params=row["params"],
                        band_mae=row["band_mae"],
                        near_mae=row["near_mae"],
                        surface_status=row["surface_status"],
                        surface_distance=row["surface_distance"],
                        train_s=row["train_s"],
                        elapsed_s=row["elapsed"],
                        exact_band_mae=row.get("exact_band_mae"),
                        output_mae_gap=row.get("output_mae_gap"),
                        attention_l1=row.get("attention_l1"),
                    )
                )
                print(outcomes[-1], flush=True)
                if longer and figures:
                    import trimesh

                    mesh = None
                    if row["surface_status"] == "ok":
                        mesh = trimesh.load(folder / "surface.ply", process=False)
                    predictions[j["method"]] = (mesh, row["band_mae"])
        if longer and figures:
            from moe_sdf.visuals import panel

            panel(d["mesh"], predictions, root / (e["object_id"] + ".png"))
    label = "pilots" if longer else "smoke"
    protocol.write_json(root / (label + ".json"), dict(config=cfg, hardware=hardware, parity=probe))
    for suffix, rows in [(".csv", outcomes), ("-curves.csv", checkpoints)]:
        with (root / (label + suffix)).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("work/checks"))
    p.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    p.add_argument("--long", action="store_true", help="Two complete five-fit development blocks")
    p.add_argument("--figures", action="store_true", help="Render matched panels with --long")
    args = p.parse_args()
    if args.figures and not args.long:
        p.error("--figures requires --long")
    torch.set_num_threads(4)
    validate(args.root, train.resolve(args.device), args.long, args.figures)
