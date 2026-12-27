"""Run the OpenMM SD and anchor decks through public Python Minimize."""

import argparse
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np
from check import check

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
device = parser.parse_args().device

here = Path(__file__).resolve().parent
inputs = here.parents[2] / "tools/openmm_oracle/inputs"


def minimize(xyz, tags, fixed, bonds, mass, alpha, budget, cap=None, *, backend=device):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(32)
    atoms = molpy.Block()
    for axis, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, column.copy())
        atoms.insert("i" + axis, np.arange(len(tags), dtype=np.int32))
    atoms.insert("tag", np.array(tags, dtype=np.int32))
    atoms.insert("mass", np.full(len(tags), mass, dtype=float))
    atoms.insert("fixed", np.array(fixed, dtype=np.int32))
    frame["atoms"] = atoms
    edges = molpy.Block()
    i, j, springs = zip(*bonds, strict=True)
    edges.insert("atomi", np.array(i, dtype=np.uint32))
    edges.insert("atomj", np.array(j, dtype=np.uint32))
    edges.insert("type_id", np.arange(len(bonds), dtype=np.uint32))
    frame["bonds"] = edges
    opt = av.Minimize(device=backend, units="lj")
    opt.set_optimizer(av.SteepestDescent(alpha, device=backend, max_step=cap))
    opt.set_evaluator(av.BondHarmonic(list(springs), [0.0] * len(bonds)))
    opt.add_criterion(av.ForceConverged(1e-10, 1e-10, 1e-10, 1e-10, 1e-12))
    result = opt.run(frame, budget)
    out = frame["atoms"]
    np.testing.assert_array_equal(out["tag"], tags)
    for axis in "xyz":
        np.testing.assert_array_equal(out["i" + axis], np.arange(len(tags)))
    positions = np.column_stack([out[c] for c in "xyz"])
    forces = np.column_stack([out["f" + c] for c in "xyz"])
    mask = np.array(fixed, dtype=bool)
    np.testing.assert_array_equal(positions[mask], np.asarray(xyz)[mask])
    state = positions, forces, frame.meta["energy"], frame.meta["stress"]
    if backend == "cuda":
        cpu, *reference = minimize(
            xyz, tags, fixed, bonds, mass, alpha, budget, cap, backend="cpu"
        )
        assert result.iterations == cpu.iterations
        assert result.converged == cpu.converged
        assert result.stop_reason == cpu.stop_reason
        for observed, expected in zip(state, reference, strict=True):
            np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=0)
    return result, *state


def trajectory():
    deck = json.loads((inputs / "sd.json").read_text())
    center = np.array(deck["center_A"])
    for case in deck["cases"]:
        name = case["name"]
        alpha = {
            "anisotropic": 0.25,
            "isotropic": 1,
            "stationary": 1,
            "bounded": 1,
            "uphill": 3,
        }[name]
        start = case["positions_A"][0]
        xyz = np.vstack((center, center + np.diag(start - center)))
        bonds = [(0, i + 1, k / 2) for i, k in enumerate(case["spring_eV_A2"])]
        for budget in range(len(case["positions_A"])):
            result, pos, force, energy, _ = minimize(
                xyz,
                [1, 2, 3, 4],
                [1, 0, 0, 0],
                bonds,
                1,
                alpha,
                budget,
                0.25 if name == "bounded" else None,
            )
            yield " ".join(
                map(
                    str,
                    (
                        name,
                        result.iterations,
                        *np.diag(pos[1:]),
                        energy,
                        *np.diag(force[1:]),
                    ),
                )
            )


check(trajectory())

# With sA = 1 the offset decreases by one cap per move. The first
# unchanged energy occurs one move after the particle reaches the center.
for offset, stop in [(0, 2), (1, 33)]:
    for budget in [0, stop - 1, stop, 100000]:
        result, pos, force, energy, stress = minimize(
            [[5, 5, 5], [5 + offset, 5, 5]],
            [1, 2],
            [1, 0],
            [(0, 1, 0.5)],
            1,
            1,
            budget,
            1 / 32,
        )
        assert result.iterations == min(stop, budget)
        assert result.converged == (budget >= stop)
        assert result.stop_reason == ("force_converged" if budget >= stop else "")
        x = max(0, offset - budget / 32)
        np.testing.assert_array_equal(pos, [[5, 5, 5], [5 + x, 5, 5]])
        np.testing.assert_allclose(force, [[x, 0, 0], [-x, 0, 0]], rtol=1e-9, atol=0)
        assert energy == x * x / 2
        np.testing.assert_array_equal(stress, [-x * x, 0, 0, 0, 0, 0])

cases = json.loads((inputs / "fixed_atom_minimize.json").read_text())
pins = (here.parent / "fixed-atom/openmm.jsonl").read_text().splitlines()
for case, line in zip(cases, pins, strict=True):
    pin = json.loads(line)
    assert case["case"] == pin["case"]
    for cap in [None, 1 / 32]:
        result, pos, force, energy, stress = minimize(
            case["xyz_A"],
            case["tags"],
            case["fixed"],
            case["bonds_eV_A2"],
            12,
            9,
            1000,
            cap,
        )
        assert result.converged and result.stop_reason == "force_converged"
        mask = np.array(case["fixed"], dtype=bool)
        ref = np.array(pin["force_eV_A"])
        np.testing.assert_allclose(pos, pin["xyz_A"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(force[mask], ref[mask], rtol=1e-9, atol=0)
        np.testing.assert_allclose(force[~mask], 0, rtol=0, atol=1e-9)
        np.testing.assert_allclose(energy, pin["energy_eV"], rtol=1e-9, atol=0)
        virial = np.asarray(pin["xyz_A"]).T @ ref
        np.testing.assert_allclose(
            stress, virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]], rtol=1e-9, atol=0
        )
        print(
            json.dumps(
                dict(
                    case=case["case"],
                    cap=cap,
                    device=device,
                    steps=result.iterations,
                    energy=energy,
                    positions=pos.tolist(),
                    forces=force.tolist(),
                    virial=list(stress),
                )
            )
        )
