"""Public singlet TDA total-force replay against signed PySCF gradients."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

HA_BOHR = 27.211386245988 / 0.529177210903


def check(pin):
    xyz = np.array(pin["positions_angstrom"])
    atoms = molpy.Block()
    for axis, column in zip("xyz", xyz.T):
        atoms.insert(axis, column.copy())
    numbers = [{"H": 1, "C": 6, "O": 8}[s] for s in pin["symbols"]]
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    frame["atoms"] = atoms
    hf = av.RHF(pin["basis"].upper(), tol=pin["conv_tol"], max_iter=pin["max_cycle"])
    hf.conv_tol_grad = pin["conv_tol_grad"]
    hf.run(frame)
    if not (hf.converged() and pin["converged"] and all(pin["td_converged"])):
        raise ValueError("Unconverged reference or roots")
    np.testing.assert_allclose(hf.energy(), pin["e_tot_ha"], atol=1e-6, rtol=0)
    td = av.TDA(hf)
    states = td.run(3)
    energies = np.array(pin["excitation_ev"][:3])
    np.testing.assert_allclose(states.energy_ev, energies, atol=1e-4, rtol=0)
    if min(np.diff(energies)) <= 1e-4:
        raise ValueError("Unresolved singlet")
    gradients = pin["total_gradients_ha_bohr"]
    for s in range(2):
        mu = states.transition_dipole_au[s]
        ref = np.array(pin["transition_dipole_au"][s])
        np.testing.assert_allclose(mu if mu @ ref >= 0 else -mu, ref, atol=1e-5, rtol=0)
        np.testing.assert_allclose(
            states.oscillator_strength[s], pin["oscillator_strength"][s], atol=1e-3, rtol=0
        )
        force = td.forces(frame, state=s, h=0.0, analytic=True) / HA_BOHR
        expected = -np.array(gradients[str(s + 1)])
        if force.shape != xyz.shape or not np.isfinite(force).all():
            raise ValueError("Invalid force")
        np.testing.assert_allclose(force, expected, atol=1e-5, rtol=0)
        for wrong in (-np.array(gradients[str(2 - s)]), -expected, expected * HA_BOHR):
            with np.testing.assert_raises(AssertionError):
                np.testing.assert_allclose(force, wrong, atol=1e-5, rtol=0)
        print(json.dumps(dict(pyscf=pin["pyscf"], geom=pin["geom"], state=s,
                              max_error_ha_bohr=float(abs(force - expected).max()))))


if __name__ == "__main__":
    water, ch2o = Path(__file__).with_name("pyscf.jsonl").read_text().splitlines()
    check(json.loads(water))
    check(json.loads(ch2o))
