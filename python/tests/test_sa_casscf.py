"""State-averaged CASSCF constructor and owned result fields."""

from itertools import pairwise

import pytest
from test_hf_bindings import h2_frame, scf


@pytest.mark.parametrize("weights", [[], [0.9], [1.2, -0.2], [float("nan")], [float("inf")]])
def test_constructor_rejects_invalid_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        scf.CASSCF(scf.RHF("STO-3G"), 2, 2, weights=weights)


def test_run_returns_read_only_root_energies_and_gradient():
    method = scf.CASSCF(scf.RHF("STO-3G"), 2, 2, weights=[1.0, 0.0])
    result = method.calc_energy(h2_frame())
    assert result.e_casscf == result.root_energies[0] < result.root_energies[1]
    assert result.orbital_gradient_norm == 0
    for field in ("orbital_gradient_norm", "root_energies"):
        with pytest.raises(AttributeError):
            setattr(result, field, getattr(result, field))
    with pytest.raises(ValueError, match="determinants"):
        scf.CASSCF(scf.RHF("STO-3G"), 1, 2, weights=[0.5, 0.5]).calc_energy(h2_frame())


def test_run_keeps_all_roots_in_energy_order_across_repeated_calls():
    weights = [0.6, 0.0, 0.3, 0.1]
    method = scf.CASSCF(scf.RHF("STO-3G"), 2, 2, weights=weights)
    first = method.calc_energy(h2_frame())
    roots = list(first.root_energies)
    assert len(roots) == len(weights)
    assert all(a < b for a, b in pairwise(roots))
    assert first.e_casscf == pytest.approx(sum(w * e for w, e in zip(weights, roots, strict=True)), abs=1e-12)
    second = method.calc_energy(h2_frame(distance=1.2))
    assert second.root_energies != roots
    assert first.root_energies == roots
