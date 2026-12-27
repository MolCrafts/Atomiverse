"""Time both ESP fits on eight waters after one converged RHF per program.

Run from the checkout with both packages installed, for example
PYTHONPATH=. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python benchmarks/compare/esp-pyscf/compare.py
Trial zero warms both implementations. Grid generation is included in each fit.
"""

import json
import os
from time import perf_counter

import atomiverse
import atomiverse.scf
import molpy
import numpy as np
import pyscf
from pyscf import gto, scf

from tools.pin_charges_oracle import chelpg_grid, esp_at, fit_esp, mk_grid

water = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
xyz = np.vstack([water + 3.217 * np.array(index) for index in np.ndindex(2, 2, 2)])
zs = [8, 1, 1] * 8
atoms = molpy.Block()
for key, column in zip("xyz", xyz.T):
    atoms.insert(key, column.copy())
atoms.insert("atomic_number", np.array(zs, dtype=np.uint32))
atoms.insert("mass", np.tile([15.999, 1.008, 1.008], 8))
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

basis = "6-31G*"
rhf = atomiverse.scf.RHF(basis, tol=1e-12, max_iter=200)
rhf.conv_tol_grad = 1e-11
rhf.run(frame)
assert rhf.converged()
mol = gto.M(atom=list(zip(zs, xyz)), basis=basis, cart=True, unit="Angstrom", verbose=0)
mf = scf.RHF(mol)
mf.conv_tol = 1e-12
mf.conv_tol_grad = 1e-11
mf.max_cycle = 200
mf.kernel()
assert mf.converged
dm = mf.make_rdm1()
models = (atomiverse.scf.MKCharges(), atomiverse.scf.ChelpgCharges())
grids = (mk_grid, chelpg_grid)
for model, grid in zip(models, grids):
    np.testing.assert_allclose(
        model.grid(frame), grid(xyz, zs), atol=1e-12, rtol=0, equal_nan=False
    )

print(
    json.dumps(
        {
            "atoms": len(zs),
            "basis": basis,
            "energy_tol": 1e-12,
            "gradient_tol": 1e-11,
            "density_tol": None,
            "max_cycles": 200,
            "threads": os.environ["OMP_NUM_THREADS"],
            "iterations": [rhf.iterations(), mf.cycles],
            "load": os.getloadavg(),
            "atomiverse": atomiverse.__version__,
            "pyscf": pyscf.__version__,
        }
    ),
    flush=True,
)
for trial in range(6):
    start = perf_counter()
    charges = [model.fit(rhf, frame) for model in models]
    elapsed = perf_counter() - start
    start = perf_counter()
    reference = []
    for grid in grids:
        points = grid(xyz, zs)
        potential = esp_at(mol, dm, points)
        reference.append(fit_esp(points, potential, xyz, 0)[0])
    oracle = perf_counter() - start
    np.testing.assert_allclose(charges, reference, atol=1e-3, rtol=0, equal_nan=False)
    assert np.max(np.abs(np.sum(charges, axis=1))) <= 1e-10
    print(
        json.dumps(
            {
                "trial": trial,
                "cpu_s": elapsed,
                "pyscf_s": oracle,
                "load": os.getloadavg(),
                "max_error_e": float(np.max(np.abs(charges - np.array(reference)))),
            }
        ),
        flush=True,
    )
