"""Replay strict EA-ADC(2) pins using the public Python method."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import ADC, RHF

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--control", choices=("sign", "strength"))
args = parser.parse_args()
records = [
    json.loads(line)
    for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines()
]
assert [(p["geom"], p["charge"], p["basis"], p["nstates"]) for p in records] == [
    ("h2", 0, "sto-3g", 2),
    ("water", 0, "sto-3g", 3),
    ("water", 2, "sto-3g", 3),
    ("h2co", 0, "6-31g", 5),
    ("h2co", 0, "sto-3g", 6),
]
geometries = {
    "h2": ([1, 1], [1, 1], [0, 0], [0, 0.74]),
    "water": ([8, 1, 1], [16, 1, 1], [0, 0.7572, -0.7572], [0.1173, -0.4692, -0.4692]),
    "h2co": (
        [6, 8, 1, 1],
        [12, 16, 1, 1],
        [0, 0, 0.943, -0.943],
        [0, 1.21, -0.587, -0.587],
    ),
}
for pin in records:
    assert pin["adc_converged"] and pin["converged"] and not pin["approx_trans_moments"]
    name, n = pin["geom"], pin["nstates"]
    numbers, masses, y, z = geometries[name]
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("mass", np.array(masses, dtype=float))
    atoms.insert("x", np.zeros(len(numbers)))
    atoms.insert("y", np.array(y, dtype=float))
    atoms.insert("z", np.array(z, dtype=float))
    frame["atoms"] = atoms
    rhf = RHF(pin["basis"].upper(), charge=pin["charge"], tol=1e-12, max_iter=200)
    rhf.conv_tol_grad = 1e-10
    rhf.run(frame)
    assert rhf.converged()
    result = ADC(rhf).ea_adc2(n)
    energy = np.array(result.energy_ev)
    strength = np.array(result.spec_factor)
    assert energy.shape == strength.shape == (n,)
    assert np.all(np.isfinite(energy)) and np.all(np.diff(energy) >= 0)
    assert np.all(np.isfinite(strength)) and np.all(strength >= 0)
    if args.control == "sign":
        energy *= -1
    if args.control == "strength":
        strength = np.roll(strength, 1)
    error = abs(energy - pin["ea_ev"])
    print(
        json.dumps(
            dict(
                geom=name,
                charge=pin["charge"],
                basis=pin["basis"],
                pyscf=pin["pyscf"],
                rhf_ha=rhf.energy(),
                iterations=rhf.iterations(),
                mp2_ha=result.e_corr_mp2_ha,
                energy_ev=energy.tolist(),
                spec_factor=strength.tolist(),
                max_error_ev=error.max(),
                max_error_strength=abs(strength - pin["spec_factor"]).max(),
            )
        ),
        flush=True,
    )
    assert abs(rhf.energy() - pin["e_tot_ha"]) <= 1e-6
    assert abs(result.e_corr_mp2_ha - pin["e_corr_mp2_ha"]) <= 1e-6
    if name == "h2":
        assert error[0] < 1e-4, "H2 EA0 mismatch"
        error = error[1:]
    assert np.all(error <= 27.211386245988e-7), "EA energy mismatch"
    np.testing.assert_allclose(strength, pin["spec_factor"], atol=1e-7, rtol=0)
