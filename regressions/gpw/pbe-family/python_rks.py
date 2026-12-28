"""Replay the periodic H2 pins, or print fresh CP2K observations with --pin."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.gpw import GpwDft, Kind

from benchmarks.periodic.adapters import STRESS_AU_IN_EV_ANG3, oracle_adapter
from benchmarks.periodic.cases import PBE_VARIANTS, _fixture, method_spec
from benchmarks.scf.hf import BOHR_IN_ANGSTROM, HARTREE_IN_EV

ENERGY_ATOL_HA = 5e-6
FORCE_ATOL_HA_BOHR = 5e-5
STRESS_ATOL_HA_BOHR3 = 5e-5


def frame_at(system, cell):
    xyz = np.array(system.positions_angstrom)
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
    pin = {
        "case": row.id,
        "engine": participant.engine,
        "version": result["metadata"]["engine_version"],
        "energy": obs["energy_hartree"],
        "forces": obs["forces_hartree_per_bohr"],
    }
    if include_stress:
        pin["stress"] = obs["stress"]
    return pin


def geometry_rows(rows):
    """Resolve the intermediate geometries, which native rows do not finish on."""
    original = rows["gpw.h2-rks.pbesol"]
    for label, case in (
        ("translated", "gpw.h2-rks-boundary.pbesol"),
        ("displaced", "gpw.h2-rks-moved.pbesol"),
    ):
        row = rows[case]
        model = row.model
        shift = np.array(model["first_atom_image"]) @ model["cell_vectors_angstrom"]
        shift[0] += model["first_atom_seed_shift_bohr"] * BOHR_IN_ANGSTROM
        path = (
            Path(__file__).resolve().parent
            / "cp2k-inputs"
            / case.replace(".", "-")
            / "input.inp"
        )
        system, geometry = _fixture("gpw", row.systems[0].id, path, 0)
        expected = np.array(original.systems[0].positions_angstrom)
        expected[0] += shift
        np.testing.assert_allclose(
            system.positions_angstrom, expected, atol=1e-14, rtol=0
        )
        np.testing.assert_array_equal(
            system.atomic_numbers, original.systems[0].atomic_numbers
        )
        for key, value in geometry.items():
            if (
                key not in ("oracle_input", "oracle_input_sha256")
                and value != original.model[key]
            ):
                raise ValueError(f"{case} changed {key}")
        # The archived coordinates already include the full transformation.
        controls = dict(
            model,
            **geometry,
            first_atom_image=[0, 0, 0],
            first_atom_seed_shift_bohr=0.0,
        )
        yield (
            label,
            shift,
            row.model_copy(update={"systems": [system], "model": controls}),
        )


def replay(row, pins, geometries):
    original = pins[row.id]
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
    frame = frame_at(system, cell)
    pbesol = row.id == "gpw.h2-rks.pbesol"
    changes = (
        geometries
        if pbesol
        else [
            ("translated", -np.sum(cell, axis=0), row),
            ("displaced", [-0.4 * BOHR_IN_ANGSTROM, 0, 0], None),
        ]
    )
    steps = [("original", 0, row), *changes, ("restored", 0, row)]
    if pbesol:
        image, seed = changes
        steps = [
            seed,
            ("original", 0, row),
            image,
            ("wrapped", seed[1] + image[1], seed[2]),
            ("restored", 0, row),
        ]
    if pbesol:
        frame["atoms"]["x"][0] += seed[1][0]
    method.build(frame)
    energy_atol = 1e-6 if pbesol else ENERGY_ATOL_HA
    force_atol = 1e-5 if pbesol else FORCE_ATOL_HA_BOHR
    for label, shift, reference in steps:
        pin = pins[reference.id] if reference else original
        position = np.array(system.positions_angstrom[0]) + shift
        for axis, value in zip("xyz", position):
            frame["atoms"][axis][0] = value
        xyz = np.column_stack([frame["atoms"][a] for a in "xyz"])
        if label == "restored":
            np.testing.assert_array_equal(xyz, system.positions_angstrom)
        energies = []
        forces = method.forces(frame)
        stored = np.column_stack([frame["atoms"]["f" + a] for a in "xyz"])
        result = method.last_result
        if not result.converged:
            raise RuntimeError("Force SCF did not converge")
        energies.extend([result.e_total, frame.meta["energy"] / HARTREE_IN_EV])
        for i, axis in enumerate("xyz"):
            np.testing.assert_array_equal(frame["atoms"][axis], xyz[:, i])
        gradients = np.array([forces, stored]) * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
        if label == "original" or (pbesol and label != "restored"):
            energy = method.run(frame)
            if not energy.converged or not method.last_result.converged:
                raise RuntimeError("Energy SCF did not converge")
            energies.extend(
                [
                    energy.e_total,
                    method.last_result.e_total,
                    frame.meta["energy"] / HARTREE_IN_EV,
                ]
            )
        samples = []
        for attempt in range(2):
            if attempt:
                frame.meta["energy"] = 42.0
                frame.meta["stress"] = [42.0] * 6
            sigma = method.stress(frame)
            samples.append(sigma.copy())
            if not method.last_result.converged or not np.isfinite(sigma).all():
                raise RuntimeError("Invalid stress result")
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
        stress = np.array(samples)[:, :3] / STRESS_AU_IN_EV_ANG3
        ds = float(np.max(np.abs(stress - pin["stress"])))
        de = float(np.max(np.abs(energies - pin["energy"])))
        df = float(np.max(np.abs(gradients - pin["forces"])))
        print(
            json.dumps(
                {
                    "case": pin["case"],
                    "geometry": label,
                    "oracle": pin["version"],
                    "iters": result.iters,
                    "max_dE_Ha": de,
                    "max_dF_Ha_Bohr": df,
                    "max_dStress_Ha_Bohr3": ds,
                    "stress_Ha_Bohr3": stress[-1].tolist(),
                },
                allow_nan=False,
            )
        )
        if label == "displaced" and (
            abs(result.e_total - original["energy"]) <= ENERGY_ATOL_HA
            or np.max(np.abs(gradients[0] - original["forces"])) <= FORCE_ATOL_HA_BOHR
        ):
            raise AssertionError("Displaced geometry matched the original pin")
        if reference is None:  # revPBE and RPBE have only the displacement control.
            continue
        targets = [pin, original] if pbesol and label == "translated" else [pin]
        for target in targets:
            np.testing.assert_allclose(
                energies, target["energy"], atol=energy_atol, rtol=0
            )
            for array in gradients:
                np.testing.assert_allclose(
                    array, target["forces"], atol=force_atol, rtol=0
                )
            for diagonal in stress:
                np.testing.assert_allclose(
                    diagonal, target["stress"], atol=STRESS_ATOL_HA_BOHR3, rtol=0
                )
                if pbesol:
                    signs = np.sign(target["stress"])
                    if label not in ("displaced", "wrapped"):
                        np.testing.assert_array_equal(signs, [1, -1, 1])
                    np.testing.assert_array_equal(np.sign(diagonal), signs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", action="store_true")
    args = parser.parse_args()
    rows = {row.id: row for row in method_spec("gpw").rows}
    base = [rows["gpw.h2-rks." + xc.lower()] for xc in PBE_VARIANTS]
    geometries = list(geometry_rows(rows))
    geometry_ids = {row.id for _, _, row in geometries}
    cases = base + [row for _, _, row in geometries]
    pins = {}
    if not args.pin:
        records = Path(__file__).with_suffix(".jsonl").read_text().splitlines()
        pins = {p["case"]: p for p in map(json.loads, records)}
        if len(records) != len(pins) or set(pins) != {row.id for row in cases}:
            raise ValueError("Expected one independent CP2K record per case")
    for row in cases:
        pin = cp2k_pin(row, include_stress=True) if args.pin else pins[row.id]
        if pin["engine"] != "cp2k" or pin["version"] != "2026.2":
            raise ValueError(f"Expected CP2K 2026.2 for {row.id}")
        for key, shape in (("energy", ()), ("forces", (2, 3)), ("stress", (3,))):
            if np.shape(pin[key]) != shape or not np.isfinite(pin[key]).all():
                raise ValueError(f"Invalid {key} for {row.id}")
        if row.id in geometry_ids:
            for key in ("oracle_input", "oracle_input_sha256"):
                if args.pin:
                    pin[key] = row.model[key]
                elif pin[key] != row.model[key]:
                    raise ValueError(f"Wrong {key} for {row.id}")
        if args.pin:
            print(json.dumps(pin, separators=(",", ":"), allow_nan=False))
    if not args.pin:
        for row in base:
            replay(row, pins, geometries)
