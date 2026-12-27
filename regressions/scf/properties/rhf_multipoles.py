"""Replay PySCF moments through Evaluate, including two negative controls."""

import argparse
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

BOHR_PER_ANGSTROM = 1.8897261245650618
PACK = np.triu_indices(3)


def evaluate(pin, cuda):
    names, coords = zip(*pin["atoms_angstrom"], strict=True)
    numbers = np.array([{"O": 8, "H": 1}[s] for s in names], dtype=np.uint32)
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(40.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", numbers)
    for key, values in zip("xyz", np.array(coords).T, strict=True):
        atoms.insert(key, values.copy())
    frame["atoms"] = atoms
    if cuda:
        from atomiverse.scf import CudaRHF

        rhf = CudaRHF("6-31G*", pin["charge"], pin["conv_tol"], pin["max_cycle"])
    else:
        rhf = av.RHF("6-31G*", pin["charge"], pin["conv_tol"], pin["max_cycle"])
        rhf.with_gradient(False)
        rhf.conv_tol_dm = pin["conv_tol"]
    driver = av.Evaluate(device="cuda" if cuda else "cpu", units="metal")
    driver.set_evaluator(rhf, multipoles=True).run(frame)
    if cuda:
        assert rhf.last_scf_on_device()
    assert rhf.converged()
    origin = np.array(frame.meta["multipole_origin"])
    np.testing.assert_allclose(
        origin, np.average(coords, axis=0, weights=numbers), atol=1e-12, rtol=0
    )
    dipole = np.array(frame.meta["dipole"]) * BOHR_PER_ANGSTROM
    quad = np.array(frame.meta["quadrupole"]) * BOHR_PER_ANGSTROM**2
    if pin["case"] == "water":
        np.testing.assert_array_equal(dipole[:2], 0)
        np.testing.assert_array_equal(quad[[1, 2, 4]], 0)
    return origin * BOHR_PER_ANGSTROM, dipole, quad


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
    return float(np.max(np.abs(actual - expected)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    results = {}
    for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines():
        pin = json.loads(line)
        case = pin["case"]
        if pin["origin"] == "nuclear":
            results[case] = evaluate(pin, args.cuda)
            if args.cuda:
                for gpu, cpu in zip(results[case], evaluate(pin, False), strict=True):
                    np.testing.assert_allclose(gpu, cpu, atol=0, rtol=1e-9)
        origin, mu, theta = results[case]
        matrix = np.array(pin["quadrupole_au"])
        check(matrix, matrix.T)
        check(theta[[0, 3, 5]].sum(), 0)
        if pin["origin"] == "fixed":
            with np.testing.assert_raises(AssertionError):
                check(mu, pin["dipole_au"])
            d = pin["origin_bohr"] - origin
            delta = pin["charge"] * np.outer(d, d) - np.outer(d, mu) - np.outer(mu, d)
            theta = theta + (1.5 * delta - 0.5 * np.eye(3) * delta.trace())[PACK]
            mu = mu - pin["charge"] * d
        else:
            check(origin, pin["origin_bohr"])
            if case == "rotated_water":
                rotation = np.array([[1, 8, 4], [8, 1, -4], [-4, 4, -7]]) / 9
                _, water_mu, water_theta = results["water"]
                tensor = np.empty((3, 3))
                tensor[PACK] = tensor[PACK[::-1]] = water_theta
                check(mu, rotation @ water_mu)
                check(theta, (rotation @ tensor @ rotation.T)[PACK])
                swapped = theta.copy()
                swapped[[1, 2]] = theta[[2, 1]]
                with np.testing.assert_raises(AssertionError):
                    check(swapped, matrix[PACK])
            if case == "translated_hydronium":
                check(mu, results["hydronium"][1])
                check(theta, results["hydronium"][2])
            if case == "water":
                check(mu, [0, 0, -0.8757858707840785])
        print(
            json.dumps(
                {
                    "case": case,
                    "origin": pin["origin"],
                    "pyscf": pin["version"],
                    "dipole_error": check(mu, pin["dipole_au"]),
                    "quadrupole_error": check(theta, matrix[PACK]),
                }
            )
        )


if __name__ == "__main__":
    main()
