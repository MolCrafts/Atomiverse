"""Point-nucleus DHF bindings and Frame publication."""

import os

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import has_domain

EV = 27.211386245988
FORCE = EV * 1.8897261245650618

if has_domain("hf"):

    @pytest.fixture
    def tilted():
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array([9, 1], dtype=np.uint32))
        for axis, x in zip("xyz", (0.31, -0.42, 0.79), strict=True):
            atoms.insert(axis, np.array([0.0, x]))
            atoms.insert("f" + axis, np.array([4.0, -3.0]))
        frame["atoms"] = atoms
        return frame

    def test_point_nucleus_forces(tilted):
        method = atv.scf.DHF("STO-3G", max_iter=200)
        method.set_convergence(1e-11, residual=1e-8)
        assert method.max_iter == 200 and method.tol == 1e-11 and method.residual == 1e-8
        forces = method.calc_forces(tilted)
        assert forces.shape == (2, 3)
        assert tilted.meta["units_style"] == "electronic"
        energy = method.energy()
        assert abs(tilted.meta["energy"] / EV - energy) <= 1e-8
        # Check the force units against one component pinned by DhfCycle.
        assert forces[0, 2] / FORCE == pytest.approx(-0.010076140484965634, abs=2e-6)
        for d, key in enumerate(("fx", "fy", "fz")):
            np.testing.assert_array_equal(tilted["atoms"][key], forces[:, d])
        assert abs(method.calc_energy(tilted).energy_ha - energy) <= 1e-8
        for d, key in enumerate(("fx", "fy", "fz")):
            np.testing.assert_array_equal(tilted["atoms"][key], forces[:, d])

    def test_energy_runs_locally(tilted, monkeypatch, capfd):
        # A launcher probe warns on a matching process marker without initialized MPI.
        monkeypatch.setenv("ATV_LAUNCHER", str(os.getpid()))
        assert atv.scf.DHF("STO-3G").calc_energy(tilted).converged
        assert "ATV_LAUNCHER" not in capfd.readouterr().err

    def test_nonempty_exponents_reject_forces_even_for_unlisted_elements(tilted):
        method = atv.scf.DHF("STO-3G", nuclear_exponents={17: 4e8})
        with pytest.raises(RuntimeError, match="DHF: forces require point nuclei"):
            method.calc_forces(tilted)

    def test_gaunt_rejects_forces_until_disabled(tilted):
        method = atv.scf.DHF("STO-3G")
        method.set_gaunt(True)
        energy = method.calc_energy(tilted).energy_ha
        with pytest.raises(RuntimeError, match="Gaunt"):
            method.calc_forces(tilted)
        assert method.energy() == energy
        for key in ("fx", "fy", "fz"):
            np.testing.assert_array_equal(tilted["atoms"][key], [4.0, -3.0])
        method.set_gaunt(False)
        assert method.calc_forces(tilted).shape == (2, 3)

    def test_failed_scf_preserves_forces(tilted):
        with pytest.raises(RuntimeError, match="did not converge"):
            atv.scf.DHF("STO-3G", max_iter=1).calc_forces(tilted)
        for key in ("fx", "fy", "fz"):
            np.testing.assert_array_equal(tilted["atoms"][key], [4.0, -3.0])

    def test_set_convergence_validates_both_thresholds_before_update():
        method = atv.scf.DHF("STO-3G", tol=1e-11, residual=1e-8)
        for tol, residual in ((0.0, 1e-7), (1e-7, np.nan)):
            with pytest.raises(ValueError, match="must be finite and positive"):
                method.set_convergence(tol, residual=residual)
            assert method.tol == 1e-11 and method.residual == 1e-8
        method.set_convergence(1e-12)
        assert method.tol == 1e-12 and method.residual is None
