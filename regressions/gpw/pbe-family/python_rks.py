"""Replay the periodic H2 pins, or print fresh CP2K observations with --pin."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np

from atomiverse.gpw import GpwDft, Kind
from benchmarks.periodic.adapters import STRESS_AU_IN_EV_ANG3, oracle_adapter
from benchmarks.periodic.cases import PBE_VARIANTS, method_spec
from benchmarks.scf.hf import BOHR_IN_ANGSTROM, HARTREE_IN_EV

ENERGY_ATOL_HA = 5e-6
FORCE_ATOL_HA_BOHR = 5e-5
STRESS_ATOL_HA_BOHR3 = 5e-5


def frame_at(system, cell, shift):
    xyz = np.array(system.positions_angstrom)
    xyz[0] += shift
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, values in zip("xyz", xyz.T):
        atoms.insert(axis, values.copy())
    atoms.insert("atomic_number", np.array(system.atomic_numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell))
    return frame


def cp2k_pin(row, *, include_stress=False):
    participant = next(p for p in row.participants if p.engine == "cp2k")
    result = oracle_adapter(row, row.systems[0], participant, 1)()
    obs = result["observables"]
    pin = dict(
        case=row.id,
        engine=participant.engine,
        version=result["metadata"]["engine_version"],
        energy=obs["energy_hartree"],
        forces=obs["forces_hartree_per_bohr"],
    )
    if include_stress:
        pin["stress"] = obs["stress"]
    return pin


def replay(row, pin):
    model = row.model
    cell = model["cell_vectors_angstrom"]
    method = GpwDft(
        [Kind(1, model["basis"], model["pseudopotential"])],
        model["cutoff_ry"],
        model["xc"],
        tol=model["tol"],
        max_iter=model["max_iter"],
        diis_depth=model["diis_depth"],
        eps_default=model["eps_default"],
    )
    system = row.systems[0]
    frame = frame_at(system, cell, 0)
    method.build(frame)
    energy = method.run(frame)
    if not energy.converged:
        raise RuntimeError("Energy SCF did not converge")
    np.testing.assert_allclose(
        [energy.e_total, frame.meta["energy"] / HARTREE_IN_EV],
        pin["energy"],
        atol=ENERGY_ATOL_HA,
        rtol=0,
    )
    for label, shift in [
        ("original", 0),
        ("translated", -np.sum(cell, axis=0)),
        ("displaced", [-0.4 * BOHR_IN_ANGSTROM, 0, 0]),
        ("restored", 0),
    ]:
        frame = frame_at(system, cell, shift)
        forces = method.forces(frame)
        stored = np.column_stack([frame["atoms"]["f" + a] for a in "xyz"])
        result = method.last_result
        energies = [result.e_total, frame.meta["energy"] / HARTREE_IN_EV]
        gradients = np.array([forces, stored]) * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
        xyz = np.column_stack([frame["atoms"][a] for a in "xyz"])
        samples = []
        for attempt in range(2):
            if attempt:
                frame.meta["energy"] = 42.0
                frame.meta["stress"] = [42.0] * 6
            sigma = method.stress(frame)
            samples.append(sigma.copy())
            assert method.last_result.converged and np.isfinite(sigma).all()
            np.testing.assert_array_equal(sigma[3:], 0)
            np.testing.assert_allclose(frame.meta["stress"], sigma * frame.box.volume())
            for i, axis in enumerate("xyz"):
                np.testing.assert_array_equal(frame["atoms"][axis], xyz[:, i])
                np.testing.assert_array_equal(frame["atoms"]["f" + axis], stored[:, i])
            energies.extend(
                [method.last_result.e_total, frame.meta["energy"] / HARTREE_IN_EV]
            )
        np.testing.assert_allclose(*samples)
        energies = np.asarray(energies)
        stress = sigma[:3] / STRESS_AU_IN_EV_ANG3
        ds = float(np.max(np.abs(stress - pin["stress"])))
        de = float(np.max(np.abs(energies - pin["energy"])))
        df = float(np.max(np.abs(gradients - pin["forces"])))
        print(
            json.dumps(
                dict(
                    case=row.id,
                    geometry=label,
                    oracle=pin["version"],
                    iters=result.iters,
                    max_dE_Ha=de,
                    max_dF_Ha_Bohr=df,
                    max_dStress_Ha_Bohr3=ds,
                    stress_Ha_Bohr3=stress.tolist(),
                ),
                allow_nan=False,
            )
        )
        if label == "displaced":
            if de <= ENERGY_ATOL_HA or df <= FORCE_ATOL_HA_BOHR:
                raise AssertionError("Displaced geometry matched the original pin")
        else:
            np.testing.assert_allclose(
                energies, pin["energy"], atol=ENERGY_ATOL_HA, rtol=0
            )
            np.testing.assert_allclose(
                stress, pin["stress"], atol=STRESS_ATOL_HA_BOHR3, rtol=0
            )
            if row.id == "gpw.h2-rks.pbesol":
                np.testing.assert_array_equal(np.sign(pin["stress"]), [1, -1, 1])
                np.testing.assert_array_equal(np.sign(stress), [1, -1, 1])
            for array in gradients:
                np.testing.assert_allclose(
                    array, pin["forces"], atol=FORCE_ATOL_HA_BOHR, rtol=0
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", action="store_true")
    args = parser.parse_args()
    rows = {row.id: row for row in method_spec("gpw").rows}
    if not args.pin:
        records = Path(__file__).with_suffix(".jsonl").read_text().splitlines()
        pins = {p["case"]: p for p in map(json.loads, records)}
    for xc in PBE_VARIANTS:
        row = rows["gpw.h2-rks." + xc.lower()]
        if args.pin:
                        forces=obs["forces_hartree_per_bohr"],
    if include_stress:
        pin["stress"] = obs["stress"]
    return pin
            pin = cp2k_pin(row, include_stress=True)
            print(json.dumps(pin, separators=(",", ":"), allow_nan=False))
        else:
            replay(row, pins[row.id])
