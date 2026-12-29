"""Restricted XDM pins, postg 1c227da0fa5490e44e3b2a5b0c9156d5aaf22cc5.

BJ 0.4283 2.4690 H.wfx pbe. H.wfx is the occupied GPW determinant
of test_gpw.hydrogen(), a 6 Å cube, one grid, 90 Ry, no wrapping.
Primitive weights include contraction, normalized solid harmonic and MO
coefficient. Occupation 2, no removed cores. Atomic units throughout.
"""

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_gpw import BASIS, PP, hydrogen

skip_module_unless("ATV_BUILD_GPW")


def _method(xc="PBE"):
    method = atv.gpw.GpwDft([atv.gpw.Kind(1, BASIS, PP)], 90, xc)
    method.set_nonperiodic(True)
    method.set_convergence(1e-10, residual=1e-9)
    method.set_dispersion(atv.gpw.XDM([atv.gpw.XDMReference(1)]))
    return method


def test_calc_energy_xdm():
    method = _method()
    frame = hydrogen()
    method.build(frame)
    result = method.calc_energy(frame)
    assert result.converged
    assert frame.meta["energy"] == pytest.approx(result.energy_ha * 27.211386245988, abs=1e-9)
    # "moments and volumes", "atomic polarizabilities", "coefficients and distances", "dispersion energy"
    atoms = [[a.m1, a.m2, a.m3, a.volume, a.alpha] for a in result.xdm_atoms]
    pairs = [result.xdm_pair(i, j) for i, j in [(0, 0), (0, 1), (1, 1)]]
    np.testing.assert_allclose(
        atoms,
        [
            [2.0043951873, 11.956109273, 112.24741285, 4.9695745432, 2.56983862],
            [2.0065835716, 11.960765174, 112.24931224, 4.9712945191, 2.57072804],
        ],
        rtol=1e-5,
        atol=0,
    )
    np.testing.assert_allclose(
        [[p.c6, p.c8, p.c10] for p in pairs],
        [
            [2.575486079, 46.08790700, 961.7921067],
            [2.577337359, 46.10485585, 961.9032836],
            [2.579190328, 46.12181166, 962.0144466],
        ],
        rtol=1e-5,
        atol=0,
    )
    assert result.e_disp == pytest.approx(-5.29054559123e-05, abs=1e-6)
    assert result.xdm_pair(1, 0).c6 == pairs[1].c6
    ref = method.dispersion.references[0]
    for atom, ratio in zip(result.xdm_atoms, result.volume_ratios, strict=True):
        assert atom.volume / ref.volume == pytest.approx(ratio)
        assert atom.alpha == pytest.approx(ratio * ref.alpha)
    with pytest.raises(IndexError):
        result.xdm_pair(2, 0)
    with pytest.raises(AttributeError):
        result.xdm_atoms[0].alpha = 0
    saved = result.xdm_atoms[0].population
    assert method.calc_energy(hydrogen(shift=0.1)).e_disp != result.e_disp
    assert result.xdm_atoms[0].population == saved
    assert result.xdm_pair(0, 1).c6 == pairs[1].c6
    method.set_dispersion(None)
    off = method.calc_energy(frame)
    assert result.energy_ha - off.energy_ha == pytest.approx(result.e_disp, abs=1e-10)
    assert off.xdm_atoms == off.volume_ratios == []
    method.set_dispersion(atv.gpw.XDM())
    free = method.calc_energy(frame)
    assert free.xdm_atoms == free.volume_ratios == []
    assert abs(free.e_disp - result.e_disp) > 1e-6
    with pytest.raises(IndexError):
        free.xdm_pair(0, 0)


def test_calc_energy_xdm_uses_optimized_orbital():
    # postg 1c227da0 BJ 0.4283 2.4690 OT.wfx pbe, "moments and volumes".
    # For H2, P = 2 c c^T gives the occupied column c = P[:, 0] / sqrt(2 P[0, 0]).
    # At this tolerance the final Hamiltonian eigenvector is measurably different.
    method = _method()
    method.set_grid(1)
    method.set_orbital_transformation(True)
    method.set_convergence(1e-3, residual=1e-3)
    frame = hydrogen()
    method.build(frame)
    result = method.calc_energy(frame)
    assert result.converged
    np.testing.assert_allclose(
        [[a.m1, a.m2, a.m3, a.volume] for a in result.xdm_atoms],
        [
            [2.0039184199, 11.955059904, 112.25045341, 4.9691342475],
            [2.0071756145, 11.962966314, 112.25989346, 4.9721127496],
        ],
        rtol=1e-5,
        atol=0,
    )


def test_set_dispersion_validates_neutral_data():
    ref = atv.gpw.XDMReference(1)
    assert len(ref.spline) == 201 and len(atv.gpw.XDMReference(8).spline) == 401
    with pytest.raises(AttributeError):
        ref.volume = 1
    with pytest.raises(ValueError, match="H or O"):
        atv.gpw.XDMReference(6)
    method = _method()
    for refs in [
        [],
        [ref, ref],
        [atv.gpw.XDMReference(1, -1, 1, ref.spline)],
        [atv.gpw.XDMReference(1, 1, np.inf, ref.spline)],
        [atv.gpw.XDMReference(1, 1, 1, [])],
        [atv.gpw.XDMReference(1, 1, 1, [[1, 2, 3, np.nan]])],
    ]:
        with pytest.raises(ValueError, match="XDM"):
            method.set_dispersion(atv.gpw.XDM(refs))
    assert method.dispersion.references[0].volume == ref.volume
    method.set_dispersion(atv.gpw.XDM([atv.gpw.XDMReference(8)]))
    frame = hydrogen()
    with pytest.raises(ValueError, match="Z=1"):
        method.build(frame)


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.set_nonperiodic(False),
        lambda m: m.set_nonperiodic(True, wrap_products=True),
        lambda m: m.set_max_iter(0),
        lambda m: m.set_spin(1, 1),
        lambda m: m.set_smearing("fermi_dirac", width_ry=0.1),
        lambda m: m.set_k_points(atv.gpw.KPointList([(0, 0, 0)], weights=[1.0])),
    ],
)
def test_build_rejects_unsupported_xdm(change):
    m = _method()
    change(m)
    with pytest.raises(ValueError, match="XDM"):
        m.build(hydrogen())


def test_build_requires_pbe():
    with pytest.raises(ValueError, match="XDM"):
        _method("PBEsol").build(hydrogen())


def test_calc_energy_requires_convergence():
    m = _method()
    m.set_max_iter(1)
    f = hydrogen()
    m.build(f)
    with pytest.raises(RuntimeError, match="converge"):
        m.calc_energy(f)


@pytest.mark.parametrize("operation", ["calc_forces", "calc_stress"])
def test_xdm_rejects_derivatives(operation):
    m = _method()
    f = hydrogen()
    m.build(f)
    with pytest.raises(ValueError, match="energy only"):
        getattr(m, operation)(f)
