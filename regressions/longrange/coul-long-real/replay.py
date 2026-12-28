"""Compare all components using fresh --full LAMMPS records and the archived pins."""

import json
import math
import sys
from pathlib import Path

import numpy as np

from tools.lammps_oracle.pin_coul_long_real import BOX, CASES, DIELECTRIC, N, lattice

# Restore the unit-dielectric self energy for this neutral lattice (alpha = 1).
SELF_OFFSET = N**3 / math.sqrt(math.pi) * (1 / DIELECTRIC - 1)


def prepare(driver, cutoff, device="cpu"):
    from atomiverse.longrange import KSpacePPPM
    from atomiverse.md import MD

    from regressions.longrange.pppm.replay import frame_for, install

    xyz, q = lattice()
    frame = frame_for({"cell": BOX * np.eye(3), "atoms": np.column_stack((xyz, q))})
    sim = (
        MD(dt=0.001, device=device, units="lj")
        if driver is MD
        else driver(device=device, units="lj")
    )
    install(sim, KSpacePPPM(1.0, mesh=(80, 80, 80), order=5), cutoff)
    if driver is MD:
        sim.set_thermo(1, keywords=["pe", "press"] if device == "cuda" else None)
    return sim, frame


def snapshot(driver, cutoff, device="cpu"):
    from atomiverse.md import MD

    sim, frame = prepare(driver, cutoff, device)
    if driver is MD:
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], np.arange(1, N**3 + 1))
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    return np.r_[frame.meta["energy"], forces[order].ravel(), frame.meta["stress"]]


def check(name, actual, ref):
    if actual.shape != ref.shape or not np.isfinite([actual, ref]).all():
        raise ValueError(name)
    delta = abs(actual - ref)
    relative = delta / np.where(ref == 0, 1, abs(ref))
    result = {"comparison": name}
    for field, section in (
        ("energy", slice(0, 1)),
        ("force", slice(1, -6)),
        ("virial", slice(-6, None)),
    ):
        i = int(relative[section].argmax())
        label = field
        if field == "force":
            label = f"{i // 3 + 1}{'xyz'[i % 3]}"
        elif field == "virial":
            label = ("xx", "yy", "zz", "xy", "xz", "yz")[i]
        result[field] = [label, relative[section][i], delta[section][i]]
    print(json.dumps(result))
    if np.any(delta > np.where(ref == 0, 1e-12, 1e-8 * abs(ref))):
        raise AssertionError(result)


def references(path):
    pins = Path(__file__).with_name("lammps-20250722.jsonl")
    vectors = {}
    with pins.open() as archive, Path(path).open() as fresh:
        for case, line, stored in zip(CASES, fresh, archive, strict=True):
            row = json.loads(line)
            force = row.pop("force")
            if row["case"] != case or len(force) != 3 * N**3:
                raise ValueError(case)
            row["force_first_last"] = force[:3] + force[-3:]
            expected = json.loads(stored)
            for key, value in expected.items():
                if key in (
                    "case",
                    "version",
                    "n",
                    "mesh",
                    "order",
                    "alpha",
                    "diff",
                    "dielectric",
                ):
                    if row[key] != value:
                        raise ValueError(key)
                else:
                    np.testing.assert_allclose(row[key], value, rtol=1e-8, atol=0)
            vdw, coul, mesh, total = row["energy"]
            np.testing.assert_allclose(vdw + coul + mesh, total, rtol=1e-8, atol=0)
            np.testing.assert_allclose(
                np.add(row["pr"], row["pk"]), row["virial"], rtol=1e-8, atol=0
            )
            vectors[case] = np.r_[total, force, row["virial"]]
    real = vectors["real"]
    reciprocal = vectors["reciprocal"]
    check("unit split", vectors["analytic"], real + reciprocal)
    check("matched raw", vectors["matched"], real + reciprocal / DIELECTRIC)
    # Only the mesh Green function needs the rounded 4 pi correction.
    mesh = reciprocal / DIELECTRIC
    mesh[0] += SELF_OFFSET
    full = vectors["matched"].copy()
    full[0] += SELF_OFFSET
    print(json.dumps(dict(self_offset=SELF_OFFSET)))
    return full, mesh, real, vectors["native"]


if __name__ == "__main__":
    from atomiverse.driver import Evaluate
    from atomiverse.md import MD

    full, mesh, real, native = references(sys.argv[1])
    for driver in (MD, Evaluate):
        total = snapshot(driver, 2.5)
        isolated = snapshot(driver, 0.5)
        check(driver.__name__ + " mesh", isolated, mesh)
        check(driver.__name__ + " real", total - isolated, real)
        check(driver.__name__ + " full", total, full)
        if abs(total[0] - native[0]) <= abs(native[0]) * 1e-8:
            raise AssertionError("Native control passed")
        print(
            json.dumps(
                dict(
                    driver=driver.__name__,
                    native_energy_error=abs(total[0] - native[0]),
                )
            )
        )
        try:
            perturbed = real * 1.0001
            # Isolate the derivative so an energy failure cannot mask a missing force gate.
            perturbed[0] = real[0]
            perturbed[-6:] = real[-6:]
            check("perturbed Lepton force control", total - isolated, perturbed)
        except AssertionError:
            pass
        else:
            raise AssertionError("Perturbed control passed")
