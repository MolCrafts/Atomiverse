"""Public MK and CHELPG charge fits on supplied potentials and CUDA RHF."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")
scf = pytest.importorskip("atomiverse.scf")
from test_scf import _h2o_pyscf_frame, _make_frame

families = ["MKCharges", "ChelpgCharges"]
backends = ["", "Cuda"] if hasattr(scf, "CudaRHF") else [""]


@pytest.mark.parametrize("prefix", backends)
@pytest.mark.parametrize("name", families)
def test_fit_potential_units_and_total(prefix, name):
    model = getattr(scf, prefix + name)()
    sites = np.array([[0, 0, 0], [0, 0, 1.0]])
    frame = _make_frame([1, 1], [1.008] * 2, sites)
    grid = [[2, 0, 0], [0, 0, 3], [0, 0, -2]]
    distances = np.linalg.norm(np.asarray(grid)[:, None] - sites, axis=2)
    expected = [0.25, 0.75]
    values = (1 / (distances * 1.8897261245650618)) @ expected
    with pytest.raises(ValueError, match="potential"):
        model.fit_potential(values[:-1], grid, frame, 1)
    electronic = model.fit_potential(
        values=values * 27.211386245988, grid=grid, frame=frame, q_tot=1
    )
    del frame.meta["units_style"]
    with pytest.raises(ValueError, match="units_style"):
        model.fit_potential(values, grid, frame, 1)
    del model, frame
    np.testing.assert_allclose(electronic, expected, atol=1e-12, rtol=0)


@pytest.mark.skipif("Cuda" not in backends, reason="requires CUDA HF")
@pytest.mark.parametrize("name", families)
def test_cuda_fit_fresh_reference(name):
    model = getattr(scf, "Cuda" + name)()
    cpu = getattr(scf, name)()
    water = _h2o_pyscf_frame()
    water.meta["energy"] = 42.0
    assert model.grid(water) == cpu.grid(water)
    with pytest.raises(ValueError, match="Bondi"):
        model.grid(_make_frame([3], [6.94], [(0, 0, 0)]))
    with pytest.raises(ValueError, match="finite"):
        model.grid(_make_frame([1], [1.008], [(np.nan, 0, 0)]))
    rhf = scf.CudaRHF("6-31G*", tol=1e-12, max_iter=200)
    with pytest.raises(TypeError):
        cpu.fit(rhf, water)
    with pytest.raises(TypeError):
        model.fit(scf.RHF("6-31G*"), water)
    with pytest.raises(RuntimeError):
        model.fit(scf.CudaRHF("6-31G*", max_iter=1), water)
    charges = model.fit(rhf, water)
    assert rhf.converged() and rhf.iterations() > 0 and np.isfinite(rhf.energy())
    assert water.meta["energy"] == 42.0
    del rhf, model, water
    assert charges[0] < 0 < min(charges[1:])
    assert abs(sum(charges)) <= 1e-10
