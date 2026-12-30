"""Static UHF dipole response at fixed nuclei."""

import atomiverse as atv
import numpy as np
import pytest
from test_scf import _HAS_HF, _make_frame

pytestmark = pytest.mark.skipif(not _HAS_HF, reason="requires ATV_BUILD_HF")


@pytest.fixture
def cation():
    return _make_frame([8, 1, 1], [16, 1, 1], [(0.05, 0.02, 0.11), (0.03, 0.80, -0.47), (-0.06, -0.72, -0.51)])


def test_polarizability(cation):
    # PySCF 2.15.1 UHF/STO-3G, cation fixture in Å, charge=1, spin=1, MINAO,
    # energy/gradient 1e-11/1e-8, conv_check=False, canonicalize within each
    # subspace. alpha_au from ucphf.solve with residual correction to 1e-10.
    expected = [
        [1.6181766813673477, 0.14999810345667144, 0.023600449323396874],
        [0.14999810345667144, 4.15378582094829, 0.05984215101482736],
        [0.023600449323397, 0.05984215101482678, 1.7906938843659297],
    ]
    method = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=300)
    method.set_init_guess("minao")
    method.set_convergence(1e-11, 1e-8)
    for i, key in enumerate(("fx", "fy", "fz")):
        cation["atoms"].insert(key, np.arange(3, dtype=float) + i)
    alpha = method.polarizability(cation)
    assert alpha.shape == (3, 3) and alpha.dtype == np.float64
    assert method.converged()
    assert method.energy() == pytest.approx(-74.65987659518713, abs=1e-7, rel=0)
    assert cation.meta["energy"] == pytest.approx(method.energy() * 27.211386245988, abs=1e-9, rel=0)
    for i, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_array_equal(cation["atoms"][key], np.arange(3) + i)
    other = method.polarizability(cation)
    assert not np.shares_memory(alpha, other)
    np.testing.assert_allclose(alpha, expected, atol=1e-5, rtol=0)
    np.testing.assert_allclose(alpha, alpha.T, atol=1e-8, rtol=0)


def test_polarizability_preserves_frame_on_failure_and_recovers(cation):
    method = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=1)
    cation.meta["energy"] = 42.0
    with pytest.raises(RuntimeError, match="converge"):
        method.polarizability(cation)
    assert cation.meta["energy"] == 42.0
    with pytest.raises(RuntimeError, match="converged"):
        method.mulliken()
    method.set_max_iter(300)
    method.set_init_guess("minao")
    assert np.isfinite(method.polarizability(cation)).all()
    assert method.converged()
    assert method.mulliken()[0].sum() == pytest.approx(1.0)
