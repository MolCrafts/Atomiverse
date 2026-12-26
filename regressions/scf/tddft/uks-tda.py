"""Replay the two PySCF UKS-TDA pins through the public Python API."""

import json
from pathlib import Path

import molpy
import numpy as np

from atomiverse import UKS, UKSTDA

cases = {
    "o2": ([8, 8], [(0, 0, 0), (0, 0, 1.2075)], 9, 7, 1e-4),
    "water": (
        [8, 1, 1],
        [(0, 0, 0.1173), (0, 0.7572, -0.4692), (0, -0.7572, -0.4692)],
        5, 4, 27.211386245988e-6,
    ),
}
pins = Path(__file__).with_suffix(".jsonl").read_text().splitlines()
assert len(pins) == len(cases)
for pin in map(json.loads, pins):
    assert pin["converged"] and pin["td_converged"] == [True] * 5
    numbers, xyz, alpha, beta, tolerance_ev = cases.pop(pin["geom"])
    atoms = molpy.Block()
    for key, values in zip("xyz", zip(*xyz)):
        atoms.insert(key, np.array(values, dtype=float))
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("mass", np.where(np.array(numbers) == 8, 15.999, 1.008))
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(50.0)
    mf = UKS("STO-3G", alpha, beta, xc="LSDA", charge=pin["charge"], tol=1e-12)
    mf.grid = "MatchPySCF"
    mf.run(frame)
    assert mf.converged()
    result = UKSTDA(mf).run(5)
    roots = result.energy_ev
    print(pin["geom"], pin["pyscf"], mf.energy(), mf.iterations(), roots)
    assert roots[0] > 0.001 * 27.211386245988
    np.testing.assert_allclose(mf.energy(), pin["e_tot_ha"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(roots, pin["excitation_ev"], atol=tolerance_ev, rtol=0)
    if pin["geom"] == "water":
        strengths = result.oscillator_strength
        print("H2O+ oscillator strengths", strengths)
        np.testing.assert_allclose(strengths, pin["oscillator_strength"], atol=1e-5, rtol=0)
