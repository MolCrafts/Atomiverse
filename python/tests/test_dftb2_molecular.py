"""Molecular SCC controls, results and errors through the public drivers."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL", "ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

se = atv.semiempirical


def water():
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
                "x": np.array([0.0, 0.96, -0.24]),
                "y": np.array([0.0, 0.0, 0.93]),
                "z": np.zeros(3),
                "mass": np.array([15.999, 1.008, 1.008]),
                "charge": np.zeros(3),
            }
        }
    )
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    return frame


@pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaDFTB2") else ["cpu"])
def test_molecular_evaluate(device):
    method = se.DFTB2(se.DftbSkSet.mio, se.DftbBoundary.cluster, device=device)
    method.set_convergence(1e-11)
    method.set_mixing(0.35)
    method.set_max_iter(100)
    driver = atv.Evaluate(device=device, units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.1))
    frame = water()
    driver.set_evaluator(method).run(frame)
    assert frame.meta["units_style"] == "metal"
    assert frame.meta["energy"] == pytest.approx(method.last_energy())
    assert method.last_scc_iterations() in range(1, method.max_iter + 1)
    assert method.last_scc_residual() <= method.tol
    assert method.mix_beta == 0.35
    assert method.last_charges().shape == (3,)
    assert all(np.isfinite(frame["atoms"]["f" + axis]).all() for axis in "xyz")


def test_molecular_device_errors():
    if not hasattr(_cpp, "_CudaDFTB2"):
        with pytest.raises(ValueError, match="CUDA"):
            se.DFTB2(se.DftbSkSet.mio, device="cuda")
        return
    for args in ({"multiplicity": 3}, {"electronic_temperature": 100}, {"boundary": se.DftbBoundary.lattice}):
        with pytest.raises(ValueError, match="closed-shell cluster"):
            se.DFTB2(se.DftbSkSet.mio, device="cuda", **args)
    method = se.DFTB2(se.DftbSkSet.threeob, se.DftbBoundary.cluster, device="cuda")
    with pytest.raises(ValueError, match="same device"):
        atv.Evaluate().set_evaluator(method)
    with pytest.raises(RuntimeError, match="neighbor list"):
        atv.Evaluate(device="cuda").set_evaluator(method).run(water())
    driver = atv.Evaluate(device="cuda", units="metal").set_neighbor(atv.neighbor.NeighborList(0.4, 0.01))
    with pytest.raises(RuntimeError, match="entire molecule"):
        driver.set_evaluator(method).run(water())
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="did not converge"):
        method.calc_forces(water())
    assert method.last_charges().size == 0
    method.set_max_iter(100)
    assert method.calc_forces(water()).shape == (3, 3)
