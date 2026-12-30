"""PySCF 2.15.1 water pins, including the first left update in the C++ tests."""

import gc
from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import water_frame


@pytest.mark.parametrize("frozen", [0, 1])
def test_ccsd_density(frozen):
    # cartesian STO-3G, NORMALIZE_GTO=False, water_frame in Angstrom.
    # O 1s 2s px py pz, H(+y) 1s, H(-y) 1s. RHF 1e guess, CCSD
    # conv_tol=1e-12, conv_tol_normt=1e-11, make_rdm1/2(ao_repr=True).
    path = Path(__file__).resolve().parents[2] / "tests/data/reference/ccsd_density_water.npy"
    pin = np.load(path)
    n, ne, en, _ = pin[:4]
    fields = []
    pos = 4
    while pos < len(pin):
        size = int(pin[pos])
        fields.append(pin[pos + 1 : pos + 1 + size])
        pos += size + 1
    s, h, eri = (x.reshape((int(n),) * rank) for x, rank in zip(fields[:3], (2, 2, 4), strict=True))
    offset = 5 + 9 * frozen
    (core, total, corr), d_ref, g_ref = fields[offset : offset + 3]
    assert core == frozen
    frame = water_frame()
    rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.set_init_guess("hcore")
    rhf.set_convergence(1e-12, residual=1e-9)
    method = atv.scf.CCSD(rhf)
    method.set_convergence(1e-11)
    method.set_frozen(frozen)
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
    method.set_frozen(1 - frozen)
    method.calc_energy(frame)
    del method, rhf, result
    gc.collect()
    np.testing.assert_allclose(d.ravel(), d_ref, atol=1e-6, rtol=0)
    np.testing.assert_allclose(g.ravel(), g_ref, atol=1e-6, rtol=0)
    np.testing.assert_allclose(d, d.T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(g, g.transpose(2, 3, 0, 1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(g, g.transpose(1, 0, 3, 2), atol=1e-12, rtol=0)
    assert abs(np.trace(s @ d) - ne) < 1e-8
    q = np.einsum("pqrs,rs->pq", g, s)
    np.testing.assert_allclose(q, (ne - 1) * d, atol=1e-8, rtol=0)
    assert abs(np.trace(s @ q) - 90) < 1e-8
    reconstructed = en + np.trace(h @ d) + 0.5 * np.sum(eri * g)
    assert abs(reconstructed - total) < 1e-8


def test_ccsd_density_failure_preserves_energy():
    frame = water_frame()
    frame.meta["energy"] = -31.0
    method = atv.scf.CCSD(atv.scf.RHF("STO-3G", tol=1e-12))
    method.set_max_iter(1)
    with pytest.raises(ValueError, match="amplitudes did not converge"):
        method.calc_density(frame)
    assert frame.meta["energy"] == -31.0
