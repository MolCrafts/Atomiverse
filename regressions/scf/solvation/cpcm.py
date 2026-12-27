"""Replay the archived PySCF 2.14.0 water electrostatic energy from Python."""

import json
import math
import time

import molpy
import numpy as np
from atomiverse import scf

start = time.monotonic()
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

gas = scf.RHF("6-31G*", tol=1e-10, max_iter=100)
sol = scf.CPCM("6-31G*", eps=78.4, radii_scale=1.2, tol=1e-10, max_iter=100)
vacuum = scf.CPCM("6-31G*", eps=1, tol=1e-10, max_iter=100)
for method in (gas, sol, vacuum):
    method.run(frame)
    assert method.converged() and 0 < method.iterations() <= 100
    assert math.isfinite(method.energy())
    assert abs(frame.meta["energy"] - 27.211386245988 * method.energy()) < 1e-9

dg = sol.e_solvent() * 627.5094740631
elapsed = time.monotonic() - start
print(json.dumps(dict(gas_ha=gas.energy(), cpcm_ha=sol.energy(),
                      solvent_ha=sol.e_solvent(), solvent_kcal_mol=dg,
                      gas_iterations=gas.iterations(), cpcm_iterations=sol.iterations(),
                      vacuum_solvent_ha=vacuum.e_solvent(), elapsed_s=elapsed)))
assert math.isfinite(dg) and dg < 0 and abs(dg + 7.95973818) <= 0.1
assert sol.energy() < gas.energy()
assert vacuum.e_solvent() == 0
assert abs(vacuum.e_solvent() * 627.5094740631 + 7.95973818) > 0.1
assert elapsed < 60
