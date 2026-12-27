"""Replay the single-rank ik pins with public Python drivers and an MD grid witness."""

import json
import subprocess
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.longrange import CoulLong, KSpacePPPM
from atomiverse.md import MD
from atomiverse.neighbor import NeighborList

from tools.lammps_oracle.pin_pppm import cases, pin

LIVE = "p5-1-0-auto"


def frame_for(case):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    cell = np.reshape(case["cell"], (3, 3))
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    np.testing.assert_array_equal(frame.box.matrix, cell)
    atoms = molpy.Block()
    sites = np.array(case["atoms"], dtype=float)
    atoms.insert("tag", np.arange(1, len(sites) + 1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(len(sites), dtype=np.uint64))
    atoms.insert("mass", np.ones(len(sites)))
    atoms.insert("charge", sites[:, 3].copy())
    for axis, values in zip("xyz", sites[:, :3].T, strict=True):
        atoms.insert(axis, values.copy())
        atoms.insert("v" + axis, np.zeros(len(sites)))
    frame["atoms"] = atoms
    return frame


def snapshot(frame):
    block = frame["atoms"]
    order = np.argsort(block["tag"])
    np.testing.assert_array_equal(block["tag"][order], [1, 2, 3, 4])
    sites = np.column_stack([block[k] for k in ("x", "y", "z", "charge")])
    forces = np.column_stack([block["f" + k] for k in "xyz"])
    return {
        "cell": np.ravel(frame.box.matrix).tolist(),
        "atoms": sites[order].tolist(),
        "pe": float(frame.meta["energy"]),
        "forces": forces[order].ravel().tolist(),
        "virial": list(frame.meta["stress"]),
    }


def compare(name, actual, ref, *, external):
    for field, shape in (
        ("cell", (9,)),
        ("atoms", (4, 4)),
        ("pe", ()),
        ("forces", (12,)),
        ("virial", (6,)),
    ):
        a, b = np.asarray(actual[field]), np.asarray(ref[field])
        if (
            a.shape != shape
            or b.shape != shape
            or not (np.isfinite(a).all() and np.isfinite(b).all())
        ):
            raise ValueError((name, field, a, b))
        if field == "cell":
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)
        elif field == "atoms":
            np.testing.assert_array_equal(a[:, 3], b[:, 3])
            delta = np.linalg.solve(
                np.reshape(ref["cell"], (3, 3)), (a[:, :3] - b[:, :3]).T
            )
            np.testing.assert_allclose(delta, np.rint(delta), rtol=0, atol=1e-12)
        elif field != "virial" or not external:
            bound = np.where(b == 0, 1e-12, abs(b) * (1e-8 if external else 1e-9))
            if np.any(abs(a - b) > bound):
                raise AssertionError((name, field, a, b, abs(a - b), bound))


def install(driver, p, cutoff):
    driver.set_neighbor(NeighborList(cutoff, 0.3))
    driver.set_evaluator(CoulLong(p.alpha, cutoff))
    driver.set_evaluator(p)


def replay(case, ref, witness, cpu):
    device = "cpu" if cpu is None else "cuda"
    name, cutoff = case["name"], case["cutoff"]
    options = {}
    if case["alpha"]:
        options["alpha"] = case["alpha"]
    if any(case["mesh"]):
        options["mesh"] = case["mesh"]
    frame = frame_for(case)
    p = KSpacePPPM.from_accuracy(
        frame,
        case["accuracy"],
        cutoff,
        order=case["order"],
        units="lj",
        **options,
    )
    if p.order != case["order"] or list(p.mesh) != ref["grid"]:
        raise AssertionError((name, p.order, p.mesh, ref["grid"]))
    printed = ref["setup"].split("G vector (1/distance) = ")[1].split()[0]
    if format(p.alpha, ".8g") != printed:
        raise AssertionError((name, p.alpha, printed))
    if "alpha" in options and p.alpha != case["alpha"]:
        raise AssertionError((name, p.alpha, case["alpha"]))
    if "mesh" in options:
        p = KSpacePPPM(order=case["order"], **options)
    evaluator = Evaluate(device=device, units="lj")
    install(evaluator, p, cutoff)
    evaluator.run(frame)
    evaluated = snapshot(frame)
    compare(name, evaluated, ref, external=True)

    frame = frame_for(case)
    md = MD(device=device, units="lj", dt=0.001)
    install(md, p, cutoff)
    if cpu is not None:
        md.set_thermo(1, keywords=["pe", "press"])
    live = name == LIVE
    if live:
        np.testing.assert_allclose(p.alpha, 0.7519347934093744, rtol=1e-14, atol=0)
        np.testing.assert_array_equal(p.mesh, [18, 20, 24])
        md.set_deform("erate", 1.0, 0.001, axis=0)
    previous = None
    for segment, steps in enumerate((0, 1, 1, 0) if live else (0,)):
        md.run(frame, steps)
        state = snapshot(frame)
        key = name + (str(segment) if segment else "")
        native = next(witness)
        if (
            native["name"] != key
            or native["grid"] != ref["grid"]
            or native["alpha"] != p.alpha
        ):
            raise AssertionError((key, native))
        compare(key, state, native, external=False)
        if not segment:
            compare(key, state, ref, external=True)
            compare(key, state, evaluated, external=False)
        record = {
            "name": key,
            "version": ref["version"],
            "grid": native["grid"],
            "alpha": p.alpha,
            "md": state,
        }
        if cpu is not None:
            baseline = cpu.pop(key)
            for field in ("name", "version", "grid", "alpha"):
                if baseline[field] != record[field]:
                    raise ValueError((key, field))
            compare(key, state, baseline["md"], external=False)
        if live:
            cell = np.reshape(case["cell"], (3, 3)).copy()
            cell[0] *= 1 + min(segment, 2) * 0.001
            np.testing.assert_allclose(state["cell"], cell.ravel(), rtol=1e-12, atol=0)
            if segment == 3:
                compare(key, state, previous, external=False)
            previous = state
            frozen = dict(
                case,
                name=key,
                cell=state["cell"],
                atoms=state["atoms"],
                alpha=p.alpha,
                mesh=list(p.mesh),
            )
            fresh = frame_for(frozen)
            evaluator = Evaluate(device=device, units="lj")
            install(evaluator, KSpacePPPM(p.alpha, mesh=p.mesh, order=p.order), cutoff)
            evaluator.run(fresh)
            evaluated = snapshot(fresh)
            oracle = pin(frozen) if cpu is None else baseline["oracle"]
            if oracle["version"] != 20250722 or any(
                oracle[k] != v for k, v in frozen.items() if k not in ("atoms", "cell")
            ):
                raise ValueError(key)
            np.testing.assert_array_equal(oracle["grid"], p.mesh)
            compare(key, state, evaluated, external=False)
            compare(key, state, oracle, external=True)
            compare(key, evaluated, oracle, external=True)
            record["oracle"] = oracle
        if cpu is not None:
            compare(key, evaluated, baseline["evaluate"], external=False)
        print(json.dumps(dict(record, evaluate=evaluated), allow_nan=False), flush=True)


def main(executable, cpu_records=None):
    cpu = None
    if cpu_records is not None:
        cpu = {}
        for line in Path(cpu_records).read_text().splitlines():
            record = json.loads(line)
            if record["name"] in cpu:
                raise ValueError("Duplicate CPU record")
            cpu[record["name"]] = record
    rows = Path(__file__).with_name("lammps-20250722.jsonl").read_text().splitlines()
    pins = {r["name"]: r for r in map(json.loads, rows)}
    inputs = list(cases())
    if len(rows) != 70 or len(pins) != 70 or set(pins) != {c["name"] for c in inputs}:
        raise ValueError("Incomplete or duplicate PPPM cases")
    lines = []
    for c in inputs:
        row = pins[c["name"]]
        if row["version"] != 20250722 or any(row[k] != v for k, v in c.items()):
            raise ValueError(c["name"])
        if c["name"].endswith("boundary"):
            np.testing.assert_array_equal(row["grid"], [5] * 3)
            # The original 5³ values are diagnostic but must still be complete.
            for key, shape in (("pe", ()), ("forces", (12,)), ("virial", (6,))):
                if np.shape(row[key]) != shape or not np.isfinite(row[key]).all():
                    raise ValueError((c["name"], key))
        fields = [
            "live" if c["name"] == LIVE else "md",
            c["name"],
            c["order"],
            c["accuracy"],
            c["cutoff"],
            c["alpha"],
            *c["mesh"],
            *c["cell"],
            len(c["atoms"]),
            *np.ravel(c["atoms"]),
        ]
        lines.append(" ".join(map(str, fields)))
    result = subprocess.run(
        [executable],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    witness = map(json.loads, result.stdout.splitlines())
    for case in inputs:
        replay(case, pins[case["name"].replace("boundary", "effective")], witness, cpu)
    if cpu:
        raise ValueError("Unexpected CPU records")
    if next(witness, None) is not None:
        raise ValueError("Unexpected companion record")


if __name__ == "__main__":
    main(*sys.argv[1:])
