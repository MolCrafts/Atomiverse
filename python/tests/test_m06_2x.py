"""M06-2X molecular interface. C++ pins the energies and analytic forces."""

import atomiverse as atv
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available
from test_vv10 import _frame

if extension_available() and hasattr(_cpp, "RKS"):

    def test_m06_2x_hydrogen():
        frame = _frame([1], [[0, 0, 0]])
        method = atv.scf.UKS("def2-SVP", 1, 0, xc="M06-2X")
        method.set_grid("Fine")
        method.set_init_guess("minao")
        method.set_damping(0.0)
        method.set_diis(8)
        method.set_convergence(1e-11, residual=1e-8)
        result = method.calc_energy(frame)
        assert result.converged
        assert result.energy_ha == pytest.approx(-0.49741164511284497, rel=0, abs=1e-8)
        forces = method.calc_forces(frame)
        assert forces.shape == (1, 3)
        assert np.isfinite(forces).all()

    def test_m06_2x_uniform_grid():
        method = atv.scf.RKS("def2-SVP", "M06-2X")
        method.set_grid(100, 770)
        assert method.grid == "SG0"
        method.set_grid(n_radial=99, n_angular=1454)
        for count in (1, 700):
            with pytest.raises(ValueError, match="Lebedev"):
                method.set_grid(100, count)
            assert (method.n_radial, method.n_angular) == (99, 1454)
        with pytest.raises(ValueError, match="n_radial"):
            method.set_grid(0, 770)
