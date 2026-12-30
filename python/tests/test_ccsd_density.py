"""CCSD densities of water through the binding, against PySCF 2.15.1."""

import gc
from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import water_frame


def test_ccsd_density():
    # cartesian STO-3G, NORMALIZE_GTO=False, water_frame in Angstrom.
    # O 1s 2s px py pz, H(+y) 1s, H(-y) 1s. RHF 1e guess, CCSD
    # conv_tol=1e-12, conv_tol_normt=1e-11, make_rdm1/2(ao_repr=True).
    path = Path(__file__).resolve().parents[2] / "tests/data/reference/ccsd_density_water.npy"
    pin = np.load(path)
    fields = []
    pos = 4
    while pos < len(pin):
        size = int(pin[pos])
        fields.append(pin[pos + 1 : pos + 1 + size])
        pos += size + 1
    # Records 14 to 16 hold the frozen=1 scalars, rdm1 and rdm2.
    core, d_ref, g_ref = fields[14:17]
    core, total, corr = core
    assert core == 1
    frame = water_frame()
    rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.set_init_guess("hcore")
    rhf.set_convergence(1e-12, residual=1e-9)
    method = atv.scf.CCSD(rhf)
    method.set_convergence(1e-11)
    method.set_frozen(1)
    result = method.calc_density(frame)
    assert isinstance(result, atv.scf.CCSDDensityResult)
    assert abs(result.e_tot - total) < 1e-8
    assert abs(result.e_corr - corr) < 1e-8
    assert max(result.t_residual, result.lambda_residual) < method.tol
    assert abs(frame.meta["energy"] - result.e_tot * 27.211386245988) < 1e-8
    d, g = result.rdm1, result.rdm2
    assert d.shape == (7, 7) and g.shape == (7, 7, 7, 7)
    for key in ("rdm1", "rdm2", "e_tot", "e_corr", "t_residual", "lambda_residual"):
        with pytest.raises(AttributeError):
            setattr(result, key, None)
    method.set_frozen(0)
    method.calc_energy(frame)
    del method, rhf, result
    gc.collect()
    np.testing.assert_allclose(d.ravel(), d_ref, atol=1e-6, rtol=0)
    np.testing.assert_allclose(g.ravel(), g_ref, atol=1e-6, rtol=0)


def test_ccsd_density_failure_preserves_energy():
    frame = water_frame()
    frame.meta["energy"] = -31.0
    method = atv.scf.CCSD(atv.scf.RHF("STO-3G", tol=1e-12))
    method.set_max_iter(1)
    with pytest.raises(ValueError, match="amplitudes did not converge"):
        method.calc_density(frame)
    assert frame.meta["energy"] == -31.0
