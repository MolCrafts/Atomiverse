"""Replay the triplet oxygen UKS full-response spectrum through public Python."""

import json
from pathlib import Path

import molpy
import numpy as np

from atomiverse import ExcitationChannel, TDDFT, UKS


def check_spectrum(energy_ev, reference_ev, tda_ev):
    assert energy_ev.shape == (5,) and (energy_ev > 0).all()
    assert (np.diff(energy_ev) >= 0).all()
    np.testing.assert_allclose(energy_ev, reference_ev, atol=1e-4, rtol=0)
    assert abs(energy_ev[3] - tda_ev[3]) >= 0.005


if __name__ == "__main__":
    full, tda = map(json.loads, Path(__file__).with_suffix(".jsonl").read_text().splitlines())
    assert (full["method"], tda["method"]) == ("uks-tddft", "uks-tda")
    for pin in (full, tda):
        assert pin["converged"] and pin["td_converged"] == [True] * 5
        assert pin["spin"] == 2 and round(pin["multiplicity"]) == 3
        assert abs(pin["e_tot_ha"] + 147.193805922283) <= 1e-4
        roots = np.asarray(pin["excitation_ev"])
        assert roots.shape == (5,) and np.isfinite(roots).all()
        np.testing.assert_allclose(roots, np.asarray(pin["excitation_ha"]) * 27.211386245988,
                                   atol=1e-10, rtol=0)

    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
    atoms.insert("x", np.zeros(2))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.array([0.0, 1.2075]))
    frame["atoms"] = atoms

    mf = UKS(full["basis"].upper(), 9, 7, "LSDA", tol=full["conv_tol"], max_iter=200)
    mf.init_guess = "minao"
    mf.grid = "MatchPySCF"
    mf.run(frame)
    assert mf.converged() and abs(mf.energy() - full["e_tot_ha"]) <= 1e-4
    assert mf.n_alpha - mf.n_beta == 2 and abs(mf.spin_square() - full["s2"]) <= 1e-4
    result = TDDFT(mf).run(5)
    assert result.channel == ExcitationChannel.singlet and result.alda and not result.tda
    check_spectrum(result.energy_ev, full["excitation_ev"], tda["excitation_ev"])
    print(json.dumps(dict(pyscf=full["pyscf"], energy_ha=mf.energy(), s2=mf.spin_square(),
                          iterations=mf.iterations(), energy_ev=result.energy_ev.tolist())))
