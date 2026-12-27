"""Replay the case directories listed in REFERENCE.md with public Python Evaluate."""

import json
import argparse
from pathlib import Path

import molpy
import numpy as np

import atomiverse as av

EV = 27.211386245988
BOHR = 0.52917726
Z = {"H": 1, "C": 6, "N": 7, "O": 8}


def replay(case, device):
    xyz = (case / "mol.xyz").read_text().splitlines()
    pin = (case / "xtb-6.8.0.pin").read_text().splitlines()
    if pin[0] != f"xtb 6.8.0 {case.name}":
        raise ValueError(f"{case}: wrong program, version or case")
    count, charge, energy = pin[1].split()
    n, charge = int(count), int(charge)
    positions = np.loadtxt(xyz[2:], dtype=str, ndmin=2)
    reference = np.loadtxt(pin[2 : n + 2], dtype=str, ndmin=2)
    if (
        n <= 0
        or int(xyz[0]) != n
        or positions.shape != (n, 4)
        or reference.shape != (n, 5)
        or not np.array_equal(positions[:, 0], reference[:, 0])
    ):
        raise ValueError(f"{case}: inconsistent atom rows")
    coords = positions[:, 1:].astype(float)
    charges = reference[:, 1].astype(float)
    forces = -reference[:, 2:].astype(float) * EV / BOHR
    if not np.isfinite(coords).all():
        raise ValueError(f"{case}: nonfinite coordinates")

    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert(
        "atomic_number", np.array([Z[s] for s in positions[:, 0]], dtype=np.uint32)
    )
    for axis, column in zip("xyz", coords.T):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    outputs = {}
    method = av.GFN0(charge=charge, device=device)
    driver = av.Evaluate(device=device, units="metal").set_evaluator(method)
    for enabled in (True, False):
        method.with_forces = enabled
        for shift in (0.025, 0.0):
            x = coords[:, 0].copy()
            x[0] += shift
            frame["atoms"]["x"] = x
            frame["atoms"]["charge"] = np.full(n, 42.0)
            driver.run(frame)
            result = frame.meta["energy"]
            q = np.array(frame["atoms"]["charge"])
            f = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
            if not np.isfinite([result, *q, *f.flat]).all():
                raise ValueError(f"{case}: nonfinite result")
            if (q == 42).any() or (not enabled and f.any()):
                raise ValueError(f"{case}: stale charge or force")
            np.testing.assert_allclose(method.last_energy(), result, atol=0, rtol=1e-12)
            outputs[enabled, shift] = {"energy": result, "charges": q, "forces": f}
            np.testing.assert_allclose(q.sum(), charge, atol=1e-10, rtol=0)
            np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-9, rtol=0)
            if shift:
                displaced = result
        if result == displaced:
            raise ValueError(f"{case}: energy unchanged after displacement")
        errors = {
            "energy_eV": abs(result - float(energy) * EV),
            "charge_e": float(np.max(np.abs(q - charges))),
            "force_eV_A": float(np.max(np.abs(f - (forces if enabled else 0)))),
        }
        print(
            json.dumps(
                dict(device=device, pin=pin[0], with_forces=enabled, errors=errors)
            )
        )
        if not (
            errors["energy_eV"] <= 1e-3
            and errors["charge_e"] <= 1e-7
            and errors["force_eV_A"] <= (1e-4 if enabled else 0)
        ):
            raise ValueError(f"{case}: outside xTB tolerances")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda", action="store_true", help="also compare CUDA with CPU"
    )
    parser.add_argument("cases", nargs="+", type=Path)
    args = parser.parse_args()
    passed = True
    for case in args.cases:
        cpu = replay(case, "cpu")
        if args.cuda:
            gpu = replay(case, "cuda")
            for key, reference in cpu.items():
                for name, value in reference.items():
                    delta = np.abs(gpu[key][name] - value)
                    scale = np.abs(value)
                    relative = np.divide(
                        delta, scale, out=np.zeros_like(delta), where=scale != 0
                    )
                    zero_mismatch = bool(np.any((scale == 0) & (delta != 0)))
                    strict = bool(np.all(delta <= 1e-9 * scale))
                    mixed = bool(np.all(delta <= 1e-12 + 1e-9 * scale))
                    print(
                        json.dumps(
                            dict(
                                case=case.name,
                                with_forces=key[0],
                                shift=key[1],
                                observable=name,
                                max_abs=float(np.max(delta)),
                                max_rel_nonzero=float(np.max(relative)),
                                zero_mismatch=zero_mismatch,
                                strict=strict,
                                mixed=mixed,
                            )
                        )
                    )
                    passed &= strict and mixed
    if not passed:
        raise SystemExit("CUDA/CPU comparison failed")
