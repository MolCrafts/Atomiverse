"""DFTB3 model changes and the lifetime of the last calculation."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _dftb3 import _molecule

se = atv.semiempirical


def _results(method):
    return (
        method.last_energy(),
        method.last_internal_energy(),
        method.last_e2(),
        method.last_e3(),
        method.last_scc_residual(),
        method.last_scc_iterations(),
        method.last_entropy(),
        method.last_electron_count(),
        tuple(method.last_charges()),
        tuple(method.last_mulliken_spin()),
        tuple(method.last_occupations()),
    )


def _check_change(method, frame, reject, change):
    method.calc_energy(frame)
    before = _results(method)
    with pytest.raises((TypeError, ValueError)):
        reject()
    assert _results(method) == before

    change()
    assert np.isnan(method.last_energy())
    assert np.isnan(method.last_internal_energy())
    assert np.isnan(method.last_e2())
    assert np.isnan(method.last_e3())
    assert np.isnan(method.last_scc_residual())
    assert method.last_scc_iterations() == 0
    assert method.last_entropy() == method.last_electron_count() == 0
    assert method.last_charges().size == method.last_occupations().size == 0
    assert not method.last_mulliken_spin()
    method.calc_energy(frame)
    assert np.isfinite(method.last_energy())
    assert method.last_charges().size == 2


@pytest.mark.parametrize(
    "setter, invalid, valid",
    [
        ("set_third_order", None, se.DftbThirdOrder.diagonal),
        ("set_hydrogen_damping", -1.0, None),
        ("set_hubbard_derivatives", [np.inf] * 96, [0.0] * 96),
        ("set_dispersion", se.DftbD3(periodic=True), se.DftbD3()),
    ],
)
def test_model_change_clears_thermal_results(setter, invalid, valid):
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
    method = se.DFTB3(se.DftbSkSet.threeob, electronic_temperature=300)
    update = getattr(method, setter)
    _check_change(method, frame, lambda: update(invalid), lambda: update(valid))


def test_set_spin_clears_results():
    frame = _molecule([8, 1], [[0.0, 0.0, 0.0], [0.98, 0.0, 0.0]])
    method = se.DFTB3(se.DftbSkSet.threeob, multiplicity=2)
    method.set_spin(se.kDftbSpinConstantsPbeHa)
    _check_change(
        method,
        frame,
        lambda: method.set_spin([]),
        lambda: method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=True),
    )
    assert len(method.last_mulliken_spin()) == 2


def test_set_k_points_clears_results():
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    method = se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.lattice)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    _check_change(
        method,
        frame,
        lambda: method.set_k_points(se.KPointList([[0, 0, 0]], [-1])),
        lambda: method.set_k_points(se.MonkhorstPack((3, 1, 1))),
    )
