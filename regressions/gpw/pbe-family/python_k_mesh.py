"""Check generated Si4 meshes against CP2K full grids or refresh them with --pin."""

import argparse
import json
from pathlib import Path

import numpy as np
from atomiverse.gpw import GpwDft, Kind
from python_rks import ENERGY_ATOL_HA, FORCE_ATOL_HA_BOHR, cp2k_pin, frame_at

from benchmarks.periodic.cases import method_spec
from benchmarks.scf.hf import BOHR_IN_ANGSTROM, HARTREE_IN_EV

CASES = ("gpw.si4-rks-kpoints.pbe", "gpw.si4-rks-centered-kpoints.pbe")


def replay(row, folded, pins):
    model = row.model
    centered = model["k_gamma_centered"]
    frame = frame_at(row.systems[0], model["cell_vectors_angstrom"], 0)
    method = GpwDft(
        [Kind(14, model["basis"], model["pseudopotential"])],
        model["cutoff_ry"],
        model["xc"],
        tol=model["tol"],
        max_iter=model["max_iter"],
        diis_depth=model["diis_depth"],
        eps_default=model["eps_default"],
        k_mesh=model["k_mesh"],
        k_gamma_centered=centered,
        k_time_reversal=folded,
    )
    method.build(frame)
    run = method.run(frame)
    run_energy = frame.meta["energy"] / HARTREE_IN_EV
    forces = method.forces(frame)
    stored = np.column_stack([frame["atoms"]["f" + a] for a in "xyz"])
    result = method.last_result
    z = [0, 0.5] if centered else ([-0.25] if folded else [-0.25, 0.25])
    for snapshot in (run, result):
        if not snapshot.converged:
            raise RuntimeError(f"{row.id} did not converge")
        np.testing.assert_array_equal(
            np.mod(snapshot.k_frac, 1), np.mod([[0, 0, k] for k in z], 1)
        )
        np.testing.assert_array_equal(snapshot.k_weights, [1 / len(z)] * len(z))
        electrons = 2 * np.dot(snapshot.k_weights, snapshot.fixed_rks_columns)
        np.testing.assert_equal(electrons, model["expected_electrons"])

    energies = np.array(
        [run.e_total, run_energy, result.e_total, frame.meta["energy"] / HARTREE_IN_EV]
    )
    gradients = np.array([forces, stored]) * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
    # Also compare the same calculation to the other centering's fixed pin.
    for case in CASES:
        pin = pins[case]
        de = float(np.max(np.abs(energies - pin["energy"])))
        df = float(np.max(np.abs(gradients - pin["forces"])))
        print(
            json.dumps(
                {
                    "case": row.id,
                    "folded": folded,
                    "reference": case,
                    "oracle": pin["version"],
                    "iters": result.iters,
                    "max_dE_Ha": de,
                    "max_dF_Ha_Bohr": df,
                },
                allow_nan=False,
            )
        )
        if case != row.id:
            if de <= ENERGY_ATOL_HA or df <= FORCE_ATOL_HA_BOHR:
                raise AssertionError("Wrong centering matched the pin")
            continue
        np.testing.assert_allclose(energies, pin["energy"], atol=ENERGY_ATOL_HA, rtol=0)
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
    for case in CASES:
        row = rows[case]
        digest = row.model["oracle_input_sha256"]
        if args.pin:
            print(json.dumps(dict(cp2k_pin(row), input_sha256=digest), allow_nan=False))
        else:
            if pins[case]["input_sha256"] != digest:
                raise ValueError(f"{case} input changed")
            for folded in (False, True):
                replay(row, folded, pins)
