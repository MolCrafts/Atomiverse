"""Evaluate the archived LAMMPS geometries with the public Python drivers."""

import argparse
import json
from itertools import combinations_with_replacement
from pathlib import Path

import molpy
import numpy as np
from atomiverse import forcefield
from atomiverse.driver import Evaluate
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.angle import Cosine
from atomiverse.potentials.bond import Fene
from atomiverse.potentials.pair import Born, LJCut, LJTypeCoeff, R4TypeCoeff


def evaluate(case, device):
    frame = molpy.Frame()
    units = case["units"]
    frame.meta["units_style"] = units
    frame.box = molpy.Box.cube(float(case["side"]))
    atoms = molpy.Block()
    for axis, values in zip(
        "xyz", np.asarray(case["positions"], dtype=float).T, strict=True
    ):
        atoms.insert(axis, values.copy())
    n = len(case["tags"])
    atoms.insert("tag", np.asarray(case["tags"], dtype=np.int32))
    atoms.insert("type_id", np.asarray(case["types"], dtype=np.uint64))
    atoms.insert("mass", np.ones(n))
    frame["atoms"] = atoms

    def topology(name, width, count=1):
        # Consecutive atom rows along the chain. Direct bonded tables use row 0.
        block = molpy.Block()
        rows = np.arange(count, dtype=np.uint64)
        for i, key in enumerate(("atomi", "atomj", "atomk", "atoml")[:width]):
            block.insert(key, rows + i)
        if name == "dihedrals":
            block.insert("type", np.array(["1-1-1-1"]))
        else:
            block.insert("type_id", np.zeros_like(rows))
        frame[name] = block

    driver = Evaluate(device=device, units=units)
    style, params = case["style"], case["params"]
    if style in ("opls", "charmm"):
        topology("dihedrals", 4)
        ff = molpy.ff.forcefield.ForceField(style, units=units)
        atom = ff.def_style("atom", "full").def_type("1", mass=1.0)
        keys = (
            ("k1", "k2", "k3", "k4")
            if style == "opls"
            else ("k", "periodicity", "phase", "w")
        )
        ff.def_style("dihedral", style).def_type(
            "1-1-1-1", atom, atom, atom, atom, **dict(zip(keys, params, strict=True))
        )
        system = forcefield.compile(ff, frame, units=units)
        frame = system.frame
        for term in system.evaluators:
            driver.set_evaluator(term)
    elif style == "fene":
        topology("bonds", 2)
        k, r0, epsilon, _sigma = params
        if epsilon != 0:
            raise ValueError("The isolated FENE spring requires zero WCA strength")
        driver.set_evaluator(Fene([k], [r0]))
    elif style == "cosine":
        topology("angles", 3)
        driver.set_evaluator(Cosine(params))
    elif style == "r4":
        strength, sigma, rc, *weights, bond_count = params
        if not 0 <= bond_count < n:
            raise ValueError("Invalid chain bond count")
        if bond_count:
            topology("bonds", 2, bond_count)
        rows = [LJTypeCoeff(t, t, 0.0, sigma) for t in sorted(set(case["types"]))]
        pair = LJCut(rows, rc, *weights)
        pair.set_r4_attraction([R4TypeCoeff(1, 1, strength, sigma, rc)])
        driver.set_neighbor(NeighborList(rc, 1.0))
        driver.set_evaluator(pair)
    elif style == "born":
        rc, shift, tail, *coeffs = params
        pairs = combinations_with_replacement(sorted(set(case["types"])), 2)
        type_i, type_j = zip(*pairs, strict=True)
        columns = np.asarray(coeffs).reshape(len(type_i), 5).T.tolist()
        pair = Born(type_i, type_j, *columns, rc, energy_shift=bool(shift))
        pair.set_tail_correction(bool(tail))
        driver.set_neighbor(NeighborList(rc, 1.0))
        driver.set_evaluator(pair)
    else:
        raise ValueError(f"Unknown style {style}")

    driver.run(frame)
    atoms = frame["atoms"]
    tags = np.asarray(atoms["tag"])
    order = np.argsort(tags)
    return {
        "id": case["id"],
        "tags": tags[order].tolist(),
        "energy": float(frame.meta["energy"]),
        "forces": np.column_stack(
            [np.asarray(atoms[k])[order] for k in ("fx", "fy", "fz")]
        ).tolist(),
        "virial": np.asarray(frame.meta["stress"]).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda", "compare"))
    args = parser.parse_args()
    with Path(__file__).with_name("lammps-20250722.jsonl").open() as cases:
        records = list(map(json.loads, cases))
    if len(records) != 47 or len({case["id"] for case in records}) != 47:
        raise ValueError("Expected 47 distinct LAMMPS cases")
    for case in records:
        if args.device == "compare":
            cpu = evaluate(case, "cpu")
            result = evaluate(case, "cuda")
            n = len(case["positions"])
            tags = list(range(1, n + 1))
            if not case["tags"] == cpu["tags"] == result["tags"] == tags:
                raise ValueError(f"{case['id']} invalid atom tags")

            shapes = {"energy": (), "forces": (n, 3), "virial": (6,)}
            inactive = not any(np.any(case[key]) for key in shapes)
            for key, shape in shapes.items():
                label = f"{case['id']} {key}"
                expected = np.asarray(case[key])
                for source, row in (("LAMMPS", case), ("cpu", cpu), ("cuda", result)):
                    values = np.asarray(row[key])
                    if values.shape != shape or not np.isfinite(values).all():
                        raise ValueError(f"{label} invalid {source} data")
                # At a right angle these harmonics have zero derivative.
                if key != "energy" and case["id"] in ("opls-right-k2", "opls-right-k4"):
                    np.testing.assert_allclose(expected, 0, atol=1e-12, err_msg=label)
                    expected = np.zeros_like(expected)
                limit = np.where(
                    expected == 0, 0 if inactive else 1e-12, 1e-8 * abs(expected)
                )
                for device, row in (("cpu", cpu), ("cuda", result)):
                    if np.any(abs(row[key] - expected) > limit):
                        raise ValueError(f"{label} {device} disagrees with LAMMPS")
                np.testing.assert_allclose(
                    result[key], cpu[key], rtol=1e-9, atol=0, err_msg=label
                )
        else:
            result = evaluate(case, args.device)
        print(json.dumps(result, allow_nan=False))
