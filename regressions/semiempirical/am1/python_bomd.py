"""Replay distorted-water AM1 NVE and optionally check OpenMOPAC or SQM pins."""

import argparse
import json
from pathlib import Path
import sys
import time

import atomiverse as av
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_nddo_checks import columns, frame_for, near

# 1 g/mol per particle times (Å/fs)^2, expressed in eV.
MV2 = 1e-3 / 6.02214076e23 * 1e10 / 1.602176634e-19


def trajectory(pin, device, dt_fs):
    frame = frame_for(pin)
    frame.meta["units_style"] = "metal"
    atoms = frame["atoms"]
    masses = np.array([16.0, 1.0, 1.0])
    atoms["mass"][:] = masses
    hydrogen = np.array([[0.01, 0.002, 0], [-0.003, 0.008, 0.001]])
    velocity = np.vstack((-hydrogen.sum(axis=0) / 16, hydrogen))
    for key, values in zip(("vx", "vy", "vz"), velocity.T):
        atoms[key][:] = values * 1000
    method = av.AM1(
        charge=0,
        multiplicity=1,
        max_iter=400,
        density_tol=1e-10,
        energy_tol=1e-12,
        device=device,
    )
    md = av.MD(device=device, units="metal")
    md.set_integrator(av.VelocityVerlet(dt_fs / 1000))
    md.set_evaluator(method)
    stride = round(0.5 / dt_fs)
    rows = []
    for i in range(21):
        count = stride if i else 0
        md.enable_profiling()
        md.run(frame, count)
        result = method.last_result()
        if md.profile()["steps"] != count or not result.converged:
            raise ValueError(f"incomplete trajectory at sample {i}")
        xyz = columns(frame, ("x", "y", "z"))
        v = columns(frame, ("vx", "vy", "vz")) / 1000
        f = columns(frame, ("fx", "fy", "fz"))
        u, k = float(frame.meta["energy"]), float(frame.meta["kinetic"])
        if not np.isfinite([xyz, v, f]).all() or not np.isfinite([u, k]).all():
            raise ValueError(f"nonfinite sample {i}")
        near(k, 0.5 * MV2 * np.sum(masses[:, None] * v**2), 1e-12)
        if not i:
            near(v, velocity, 1e-15)
            near(u, pin["total_energy_ev"], 1e-6)
            near(f, pin["forces_ev_angstrom"], 1e-5)
        rows.append(
            dict(
                dt_fs=dt_fs,
                time_fs=0.5 * i,
                xyz=xyz.tolist(),
                velocity=v.tolist(),
                forces=f.tolist(),
                energy=u,
                kinetic=k,
                iterations=result.iterations,
            )
        )
    total = np.array([r["energy"] + r["kinetic"] for r in rows])
    drift = np.max(np.abs(total - total[0]))
    if not 0 < drift <= 0.001:
        raise ValueError(f"energy drift {drift} eV")
    return rows, drift


def compare(rows, path, pin, device):
    refs = [json.loads(line) for line in path.read_text().splitlines()]
    if not refs:
        raise ValueError("empty oracle archive")
    mopac = "oracle_version" in refs[0]
    if mopac:
        sys.path.insert(0, str(ROOT / "tools/tb_oracle"))
        from extract_mopac_pin import EV_TO_KCAL_MOL

        for ref in refs:
            if (ref["method"], ref["oracle_version"], ref["elements"]) != (
                "AM1",
                "23.2.5",
                ["O", "H", "H"],
            ):
                raise ValueError("unexpected OpenMOPAC pin")
            near(ref["xyz"], ref["coordinates_angstrom"], 1e-10)
            ref["energy"] = ref["total_energy_kcal_mol_printed"] / EV_TO_KCAL_MOL
            ref["forces"] = ref["forces_ev_angstrom"]
        version = "OpenMOPAC 23.2.5"
    else:
        version = "AMBER SQM VERSION 19"
        if any(ref["version"] != version for ref in refs):
            raise ValueError("unexpected SQM version")
        # Keep the native trajectory and the archived coordinates fixed.
        # Evaluate the SQM Hamiltonian on each sampled Frame via MD.run(0).
        frame = frame_for(pin)
        frame.meta["units_style"] = "metal"
        frame["atoms"]["mass"][:] = [16.0, 1.0, 1.0]
        method = av.AM1(device=device, sto6g=True, max_iter=400,
                        density_tol=1e-10, energy_tol=1e-12)
        md = av.MD(device=device, units="metal")
        md.set_integrator(av.VelocityVerlet(0.0001))
        md.set_evaluator(method)
        matched = []
        for sample in rows:
            for key, values in zip("xyz", np.asarray(sample["xyz"]).T):
                frame["atoms"][key][:] = values
            md.run(frame, 0)
            if not method.last_result().converged:
                raise ValueError("SQM convention did not converge")
            near(columns(frame, ("x", "y", "z")), sample["xyz"], 1e-10)
            matched.append(
                dict(
                    sample,
                    energy=float(frame.meta["energy"]),
                    forces=columns(frame, ("fx", "fy", "fz")),
                )
            )
        rows = matched
    du, df = [], []
    for row, ref in zip(rows, refs, strict=True):
        if (row["dt_fs"], row["time_fs"]) != (ref["dt_fs"], ref["time_fs"]):
            raise ValueError("missing or out-of-order sample")
        if np.shape(ref["xyz"]) != (3, 3):
            raise ValueError("incomplete oracle coordinates")
        near(row["xyz"], ref["xyz"], 1e-10)
        du.append(
            abs(
                (row["energy"] - rows[0]["energy"])
                - (ref["energy"] - refs[0]["energy"])
            )
        )
        forces = np.asarray(ref["forces"])
        if forces.shape != (3, 3):
            raise ValueError("incomplete oracle forces")
        # Check the sign independently of any differences between Hamiltonians.
        if mopac:
            gradients = np.array(ref["gradient_kcal_mol_angstrom"])
            conversion = EV_TO_KCAL_MOL
        else:
            gradients = np.array(
                [line.split()[-3:] for line in ref["raw"][2:]], dtype=float
            )
            conversion = 23.061
        if gradients.shape != forces.shape or not np.allclose(
            gradients, -conversion * forces, atol=1e-13, rtol=0
        ):
            raise ValueError(f"{version} gradient sign or conversion mismatch")
        df.append(np.abs(forces - row["forces"]))
    energy, force = np.max(du), np.max(df)
    print(
        version,
        "max |ΔU error| (eV)",
        energy,
        "max |force error| (eV/Å)",
        force,
    )
    if not (energy <= 1e-6 and force <= 1e-5):
        raise ValueError(f"{version} trajectory comparison failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    pin = json.loads(
        (ROOT / "tools/tb_oracle/inputs/mopac/live-23.2.5/pins.json").read_text()
    )["am1-water"]
    rows, drifts = [], []
    for dt in (0.1, 0.05):
        start = time.perf_counter()
        samples, drift = trajectory(pin, args.device, dt)
        elapsed = time.perf_counter() - start
        rows.extend(samples)
        drifts.append(drift)
        print(
            args.device,
            "3 atoms",
            dt,
            "fs",
            drift,
            "eV drift",
            10 / dt / elapsed,
            "steps/s",
        )
    print("drift ratio", drifts[1] / drifts[0])
    if drifts[1] > 0.4 * drifts[0]:
        raise ValueError("timestep refinement failed")
    if args.samples:
        args.samples.write_text(
            "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
        )
    if args.reference:
        compare(rows, args.reference, pin, args.device)


if __name__ == "__main__":
    main()
