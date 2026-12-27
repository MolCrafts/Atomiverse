"""Check public RHF energies and the determinant records from rhf_diis.cpp."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np

from atomiverse import scf


def check(case, record):
    numbers, positions = zip(*case["atoms_angstrom"], strict=True)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
    for key, column in zip("xyz", np.array(positions).T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    space, start = case["space"], case["start"]
    energies = {}
    for budget in (1, 4, 5, 8, case["max_cycle"]):
        rhf = scf.RHF(case["basis"], tol=case["conv_tol"], max_iter=budget)
        rhf.init_guess = "hcore"
        rhf.conv_tol_grad = case["conv_tol_grad"]
        rhf.damping = case["damp"]
        rhf.diis_space = space
        rhf.diis_start_cycle = start
        rhf.run(frame)
        if budget == case["max_cycle"]:
            expected = case["energy"]
            assert case["converged"] and rhf.converged()
        else:
            assert not rhf.converged() and rhf.iterations() == budget
            expected = (
                case["initial"]
                if budget == 1
                else case["trajectory"][budget - 2]["e_tot"]
            )
        energies[budget] = rhf.energy()
        assert abs(rhf.energy() - expected) <= 1e-8, (
            space,
            start,
            budget,
            rhf.energy(),
            expected,
        )

    energy, *values = record
    assert abs(energy - case["energy"]) <= 1e-8
    n = len(case["occupations"])
    np.testing.assert_array_equal(values[:n], case["occupations"])
    occupied = np.asarray(values[n:]).reshape(n, -1)
    overlap = np.asarray(case["overlap"])
    np.testing.assert_allclose(
        occupied.T @ overlap @ occupied, np.eye(occupied.shape[1]), atol=1e-10, rtol=0
    )
    cross = occupied.T @ overlap @ np.asarray(case["occupied"])
    sigma = np.linalg.svd(cross, compute_uv=False)
    sine = np.sqrt(np.maximum(0, 1 - sigma[-1] ** 2))
    assert sine <= 1e-6, (space, start, sine)
    print(
        json.dumps(
            dict(
                pyscf=case["pyscf"],
                space=space,
                start=start,
                energies=energies,
                sine=sine,
            )
        )
    )


if __name__ == "__main__":
    records = {}
    for line in sys.stdin:
        if line.startswith("RHF "):
            _, depth, cycle, *data = line.split()
            records[int(depth), int(cycle)] = list(map(float, data))
    pins = Path(__file__).with_name("rhf_diis_pyscf.jsonl")
    for line in pins.read_text().splitlines():
        pin = json.loads(line)
        check(pin, records.pop((pin["space"], pin["start"])))
    assert not records
