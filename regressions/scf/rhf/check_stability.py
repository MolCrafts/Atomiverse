"""Compare public RHF stability results with the adjacent PySCF operator pins."""

import json
from pathlib import Path

import molpy
import numpy as np

from atomiverse import RHF, Stability


def mode_error(direction, modes):
    vector = direction.ravel() / np.linalg.norm(direction)
    sine = np.linalg.norm(vector - modes.T @ (modes @ vector))
    if not sine <= 1e-5:
        raise AssertionError(f"instability direction sine {sine}")
    return sine


def check(case):
    xyz = np.array(case["hydrogen_angstrom"], dtype=float)
    n = len(xyz)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for name, column in zip("xyz", xyz.T):
        atoms.insert(name, column.copy())
    atoms.insert("mass", np.full(n, 1.008))
    atoms.insert("atomic_number", np.ones(n, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    rhf = RHF(case["basis"], tol=case["conv_tol"])
    rhf.init_guess = "hcore"
    rhf.conv_tol_grad = case["conv_tol_grad"]
    rhf.run(frame)
    result = Stability(rhf).run()
    errors = {}
    for name in ("internal", "external"):
        reference = case["channels"][name]
        error = abs(getattr(result, name + "_eigenvalue") - reference["hartree"])
        if (
            not error <= 1e-6
            or getattr(result, name + "_stable") != reference["stable"]
        ):
            raise AssertionError((case["basis"], xyz, name, error))
        errors[name] = error
    seed = result.rotated_C
    overlap = np.asarray(case["overlap"])
    np.testing.assert_allclose(
        seed.T @ overlap @ seed, np.eye(len(seed)), atol=1e-7, rtol=0
    )
    occ = n // 2
    projected = np.asarray(case["coefficients"]).T @ overlap @ seed[:, :occ]
    if result.external_stable:
        np.testing.assert_allclose(projected[occ:], 0, atol=1e-7)
    else:
        # The graph of the rotated occupied space has singular values tan(theta).
        graph = projected[occ:] @ np.linalg.inv(projected[:occ])
        u, tangents, vt = np.linalg.svd(graph, full_matrices=False)
        direction = (u * np.arctan(tangents)) @ vt
        modes = np.asarray(case["channels"]["external"]["modes"])
        errors["sine"] = mode_error(direction, modes)
        if modes.shape[1] > modes.shape[0]:
            orthogonal = np.linalg.svd(modes, full_matrices=True)[2][-1]
            try:
                mode_error(orthogonal, modes)
            except AssertionError:
                errors["orthogonal_rejected"] = True
            else:
                raise AssertionError("orthogonal negative control passed")
    print(
        json.dumps(
            dict(
                pyscf=case["pyscf"],
                basis=case["basis"],
                xyz=xyz.tolist(),
                errors=errors,
            )
        )
    )


if __name__ == "__main__":
    for line in (
        Path(__file__).with_name("rhf_stability_pyscf.jsonl").read_text().splitlines()
    ):
        check(json.loads(line))
