"""Replay the six PySCF ionization records via the public Python interface."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import ADC, RHF

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ordinary-as-cvs", action="store_true")
args = parser.parse_args()
records = [
    json.loads(line)
    for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines()
]
assert [(r["geom"], r["ncvs"], r["nstates"]) for r in records] == [
    ("water", None, 5),
    ("water", 1, 1),
    ("h2co", None, 5),
    ("h2co", 1, 1),
    ("h2co", 2, 2),
    ("h2co", 2, 114),
]

# Only PySCF reports normalized one-hole amplitudes. Oxygen is the deeper core.
oxygen, carbon = np.array(records[-1]["core_weights"])
assert np.argmax(carbon) == 0 and np.argmax(oxygen) == 49
np.testing.assert_allclose(
    [carbon[0], oxygen[49]],
    [0.8286922953403802, 0.7713308431004727],
    rtol=0,
    atol=1e-12,
)

for name, numbers, mass, y, z in [
    (
        "water",
        [8, 1, 1],
        [16.0, 1.0, 1.0],
        [0.0, 0.7572, -0.7572],
        [0.1173, -0.4692, -0.4692],
    ),
    (
        "h2co",
        [6, 8, 1, 1],
        [12.0, 16.0, 1.0, 1.0],
        [0.0, 0.0, 0.943, -0.943],
        [0.0, 1.21, -0.587, -0.587],
    ),
]:
    frame = molpy.Frame()
    atoms = molpy.Block()
    atoms.insert("x", np.zeros(len(numbers)))
    atoms.insert("y", np.array(y))
    atoms.insert("z", np.array(z))
    atoms.insert("mass", np.array(mass))
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    frame.meta["units_style"] = "electronic"
    rhf = RHF("STO-3G", charge=0, tol=1e-12, max_iter=200)
    rhf.conv_tol_grad = 1e-12
    rhf.run(frame)
    assert rhf.converged()
    energy = frame.meta["energy"]
    adc = ADC(rhf)
    for pin in records:
        if pin["geom"] != name:
            continue
        assert pin["converged"] and pin["adc_converged"]
        c, n = pin["ncvs"], pin["nstates"]
        if c is None:
            result = adc.ip_adc2(n)
            repeat = adc.cvs_ip_adc2(sum(numbers) // 2, n)
        else:
            result = adc.ip_adc2(n) if args.ordinary_as_cvs else adc.cvs_ip_adc2(c, n)
            repeat = adc.cvs_ip_adc2(c, n)
        values = np.array(result.energy_ev)
        assert values.shape == (n,) and np.all(np.diff(values) >= 0)
        assert abs(rhf.energy() - pin["e_tot_ha"]) <= 1e-6
        assert abs(result.e_corr_mp2_ha - pin["e_corr_mp2_ha"]) <= 1e-6
        error = np.abs(values - pin["ip_ev"])
        if not np.all(error < 1e-4):
            raise SystemExit(f"{name} core={c} IP mismatch {error.max()} eV")
        np.testing.assert_allclose(repeat.energy_ev, values, rtol=1e-9, atol=0)
        assert frame.meta["energy"] == energy
        print(
            json.dumps(
                {
                    "geom": name,
                    "core": c,
                    "n": n,
                    "pyscf": pin["pyscf"],
                    "rhf_ha": rhf.energy(),
                    "mp2_ha": result.e_corr_mp2_ha,
                    "energy_ev": result.energy_ev,
                    "max_error_ev": error.max(),
                }
            )
        )
