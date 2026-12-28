"""Replay the OpenMM Reference records through public Python drivers."""

import json
import math
import sys
from pathlib import Path
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parents[2] / "tools/openmm_oracle/inputs"


def columns(frame, prefix):
    return np.column_stack([frame["atoms"][prefix + k] for k in "xyz"])


def check(frame, pin, anchors, strict):
    xyz = columns(frame, "")
    force = columns(frame, "f")
    energy = frame.meta["energy"]
    np.testing.assert_allclose(force, pin["force_eV_A"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(energy, pin["energy_eV"], atol=1e-7, rtol=0)
    if not strict:
        return
    virial = (xyz - xyz[0]).T @ force
    for got, ref in [
        (force, pin["force_eV_A"]),
        (energy, pin["energy_eV"]),
        (virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]], pin["virial_eV"]),
    ]:
        mag = np.abs(ref)
        np.testing.assert_array_less(
            np.abs(got - np.asarray(ref)), np.where(mag < 1e-12, 1e-9, 1e-9 * mag)
        )
    target = np.array(pin["xyz_A"])
    if anchors:
        np.testing.assert_allclose(xyz, target, atol=1e-9, rtol=0)
    else:
        for section in (slice(0, 4), slice(4, None)):
            a, b = xyz[section], target[section]
            np.testing.assert_allclose(
                np.linalg.norm(a[:, None] - a, axis=2),
                np.linalg.norm(b[:, None] - b, axis=2),
                atol=1e-9,
                rtol=0,
            )
        np.testing.assert_allclose(
            np.linalg.det(xyz[1:4] - xyz[0]),
            np.linalg.det(target[1:4] - target[0]),
            atol=1e-9,
            rtol=0,
        )


def run(deck, case, initial, minimum, negative=False):
    chain = case["case"] == "chain"
    xyz = np.array(initial["xyz_A"])
    n = len(xyz)
    count = n if chain else 4
    fixed = np.arange(n) < case.get("anchors", 0)
    if chain:
        fixed[[0, -1]] = True
    if negative:
        fixed[0] = False
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(100.0)
    atoms = molpy.Block()
    images = np.arange(n, dtype=np.int32)[:, None] + np.arange(3, dtype=np.int32)
    for j, k in enumerate("xyz"):
        atoms.insert(k, xyz[:, j].copy())
        atoms.insert("i" + k, images[:, j].copy())
    atoms.insert("type_id", np.zeros(n, dtype=np.uint32))
    atoms.insert("mass", np.full(n, 12.0))
    frame["atoms"] = atoms
    for width, key in enumerate(("bonds", "angles", "dihedrals"), 2):
        rows = [list(range(i, i + width)) for i in range(count - width + 1)]
        if width == 2:
            if case.get("ac"):
                rows.append([0, 2])
            if case.get("duplicate"):
                rows.append([2, 3])
            if case.get("pair"):
                rows.append([4, 5])
        block = molpy.Block()
        for k, values in zip("ijkl", zip(*rows)):
            block.insert("atom" + k, np.array(values, dtype=np.uint32))
        block.insert(
            "type_id", np.array([row == [0, 2] for row in rows], dtype=np.uint32)
        )
        frame[key] = block
    opt = av.Minimize(units="metal")
    evaluator = av.Evaluate(units="metal")
    for driver in (opt, evaluator):
        driver.set_evaluator(
            av.BondHarmonic(
                [deck["bond_K_eV_A2"]] * 2, [deck.get("length_A", 1), math.sqrt(2)]
            )
        )
        driver.set_evaluator(
            av.AngleHarmonic(
                [deck["angle_K_eV_rad2"]], [math.radians(deck.get("angle_deg", 90))]
            )
        )
        driver.set_evaluator(
            av.DihedralFourier(
                [[av.TorsionTerm(deck["torsion_K_eV"], 1, deck.get("phase_rad", 0))]]
            )
        )
    optimizer = av.InternalCoordinates(1.0 if chain else 0.8)
    opt.set_optimizer(optimizer)
    tol = deck.get("tolerance_eV_A", 1e-10)
    opt.add_criterion(av.ForceConverged(tol, tol, tol, tol, 1e-12))
    evaluator.run(frame)
    check(frame, initial, fixed.any(), True)
    frame["atoms"].insert("fixed", fixed.astype(np.int32))
    opt.build()
    limit = deck.get("limit", 1000)
    start = perf_counter()
    result = opt.run(frame, limit)
    elapsed = perf_counter() - start
    print(
        json.dumps(
            dict(
                case=case["case"],
                seconds=elapsed,
                iterations=result.iterations,
                lsqr=optimizer.inner_iterations,
                energy=frame.meta["energy"],
                converged=result.converged,
            )
        )
    )
    if not result.converged or result.iterations >= limit:
        raise RuntimeError("Minimization failed to converge")
    if negative:
        assert abs(frame.meta["energy"] - minimum["energy_eV"]) <= 1e-7
        return
    np.testing.assert_array_equal(
        columns(frame, "")[fixed].view(np.uint64), xyz[fixed].view(np.uint64)
    )
    np.testing.assert_array_equal(columns(frame, "i")[fixed], images[fixed])
    check(frame, minimum, fixed.any(), not chain)
    if "fixed" in frame["atoms"]:
        del frame["atoms"]["fixed"]
    evaluator.run(frame)
    check(frame, minimum, fixed.any(), not chain)


if __name__ == "__main__":
    if "--launcher" in sys.argv:
        driver = av.Minimize(units="metal")
        driver.set_optimizer(av.InternalCoordinates())
        driver.set_evaluator(av.BondHarmonic([0.5], [1.0]))
        try:
            driver.run(molpy.Frame(), 1)
        except RuntimeError as exc:
            assert "payload cannot carry InternalCoordinates" in str(exc)
        else:
            raise AssertionError("Launcher accepted a local optimizer")
        sys.exit(0)
    for name, archive in [("chain", "chain"), ("coordinates", "openmm")]:
        if "--chain" in sys.argv and name != "chain":
            continue
        deck = json.loads((INPUTS / f"internal_{name}.json").read_text())
        records = iter(
            map(json.loads, (HERE / f"{archive}.jsonl").read_text().splitlines())
        )
        for case in deck.get("cases", [{"case": "chain"}]):
            initial, minimum = next(records), next(records)
            assert initial["case"] == minimum["case"] == case["case"]
            run(deck, case, initial, minimum)
            if case["case"] == "strained":
                try:
                    run(deck, case, initial, minimum, negative=True)
                except AssertionError:
                    print(json.dumps({"control": "released anchor", "rejected": True}))
                else:
                    raise AssertionError("Anchor release went undetected")
