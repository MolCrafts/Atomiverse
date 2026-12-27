"""Check public RHF and UHF populations against all archived PySCF pins."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import scf


def prepare(pin):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(40.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(pin["z"], dtype=np.uint32))
    for key, values in zip("xyz", np.array(pin["angstrom"]).T, strict=True):
        atoms.insert(key, values.copy())
    frame["atoms"] = atoms
    na, nb = pin["nelec"]
    options = dict(charge=pin["charge"], tol=pin["tol"], max_iter=pin["max_iter"])
    if na == nb:
        mf = scf.RHF(pin["basis"], **options)
    else:
        mf = scf.UHF(pin["basis"], na, nb, **options)
    mf.init_guess = pin["guess"]
    mf.conv_tol_grad = pin["grad"]
    for key in ("damping", "diis_start_cycle", "diis_space"):
        if key in pin:
            setattr(mf, key, pin[key])
    return mf, frame


def solve(pin):
    mf, frame = prepare(pin)
    mf.run(frame)
    if not mf.converged():
        raise RuntimeError(
            f"{pin['geometry']} {pin['basis']} failed after {mf.iterations()} cycles"
        )
    return mf


if __name__ == "__main__":
    records = Path(__file__).with_name("pins.jsonl").read_text().splitlines()
    for record in records:
        case = json.loads(record)
        method = solve(case)
        q, m = method.mulliken()
        alpha, beta = case["nelec"]
        expected = np.r_[case["charges"], case["spins"], case["charge"], alpha - beta]
        actual = np.r_[q, m, q.sum(), m.sum()]
        print(
            json.dumps(
                dict(
                    pyscf=case["pyscf"],
                    geometry=case["geometry"],
                    basis=case["basis"],
                    cycles=method.iterations(),
                    energy_ha=method.energy(),
                    charges=q.tolist(),
                    spins=m.tolist(),
                    max_error=float(np.max(np.abs(actual - expected))),
                ),
                allow_nan=False,
            ),
            flush=True,
        )
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0, equal_nan=False)
