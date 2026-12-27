"""Public RHF convergence controls for a pair of parallel waters."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")
scf = pytest.importorskip("atomiverse.scf")


def test_run_requires_density_convergence_for_parallel_waters():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(40.0)
    frame["atoms"] = molpy.Block(
        {
            "atomic_number": np.tile(np.array([8, 1, 1], dtype=np.uint32), 2),
            "mass": np.tile([15.999, 1.008, 1.008], 2),
            "x": np.repeat([0.0, 4.0], 3),
            "y": np.tile([0.0, 0.7572, -0.7572], 2),
            "z": np.tile([0.1173, -0.4692, -0.4692], 2),
        }
    )
    ordinary = scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    ordinary.run(frame)
    assert ordinary.converged()
    strict = scf.RHF("STO-3G", tol=1e-12, max_iter=ordinary.iterations())
    strict.conv_tol_grad = 1e-6
    strict.conv_tol_dm = 1e-12
    strict.run(frame)
    assert not strict.converged()
    assert strict.iterations() == ordinary.iterations()
