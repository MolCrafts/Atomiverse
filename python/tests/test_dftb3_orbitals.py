"""Molecular DFTB3 spectrum ownership, units and lifetime."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _dftb3 import _molecule


@pytest.mark.parametrize("entry", ["calc_energy", "calc_forces", "calc_stress", "run"])
@pytest.mark.parametrize(
    "invalid, error",
    [("none", TypeError), ("object", RuntimeError), ("unknown", ValueError), ("lj", ValueError), ("odd", ValueError)],
)
def test_rejected_frame_clears_molecular_orbitals(entry, invalid, error):
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, electronic_temperature=300.0)
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
    frame.meta["units_style"] = "metal"
    target = atv.Evaluate(units="metal").set_evaluator(method) if entry == "run" else method
    method.calc_energy(frame)
    assert method.last_homo_lumo_gap() is not None

    bad = frame.copy()
    if invalid == "none":
        bad = None
    elif invalid == "object":
        bad = object()
    elif invalid == "odd":
        bad["atoms"]["atomic_number"][0] = 8
    else:
        bad.meta["units_style"] = invalid
    with pytest.raises(error):
        getattr(target, entry)(bad)
    assert (method.last_orbital_energies().size, method.last_occupations().size, method.last_homo_lumo_gap()) == (
        0,
        0,
        None,
    )

    if entry == "calc_stress":
        method.calc_forces(frame)
    else:
        getattr(target, entry)(frame)
    assert method.last_orbital_energies().size == method.last_occupations().size == 2
    assert method.last_homo_lumo_gap() is not None


def test_molecular_levels_and_gap_follow_frame_units():
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, electronic_temperature=300.0)
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
    assert method.last_orbital_energies().size == method.last_occupations().size == 0
    assert method.last_homo_lumo_gap() is None
    method.calc_energy(frame)
    levels = method.last_orbital_energies()
    occupations = method.last_occupations()
    assert levels.shape == occupations.shape == (2,)
    assert method.last_homo_lumo_gap() == levels[1] - levels[0] > 0
    levels[:] = occupations[:] = np.nan
    levels = method.last_orbital_energies()
    occupations = method.last_occupations()
    assert np.isfinite(levels).all() and np.isfinite(occupations).all()

    method.calc_forces(atv.units.convert(frame, "real"))
    kcal_per_mol_per_ev = 23.060547830619
    np.testing.assert_allclose(method.last_orbital_energies(), levels * kcal_per_mol_per_ev, rtol=1e-9, atol=0)
    assert method.last_homo_lumo_gap() == pytest.approx((levels[1] - levels[0]) * kcal_per_mol_per_ev, rel=1e-9)
    np.testing.assert_allclose(method.last_occupations(), occupations, rtol=1e-9, atol=0)

    frame["atoms"]["atomic_number"][0] = 8
    with pytest.raises(ValueError, match="even electron count"):
        method.calc_energy(frame)
    assert method.last_orbital_energies().size == method.last_occupations().size == 0
    assert method.last_homo_lumo_gap() is None
