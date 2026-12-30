"""Isolated D3 through Evaluate, in electron units."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF", "ATV_BUILD_POTENTIALS")

import atomiverse as atv

# simple-dftd3 1.7.0, dftd3_get_dispersion, isolated PBE, alpha=14.
# Hard cutoffs (pair, ATM, coordination) = (60, 40, 40) Bohr. Each pair
# gives E [Ha] and -gradient [Ha/Bohr] of the last atom for s9=0, then s9=1.
_Z = [6, 7, 8, 1, 6, 8]
_XYZ = np.array(
    [[0, 0, 0], [3.52, 0.24, -0.15], [1.23, 5.04, 0.81], [-2.48, 0.16, 0.31], [5.2, 5.7, 2.1], [1.2, 1.4, 5.3]]
)
_PINS = [
    (
        atv.scf.D3BJ,
        (-0.003630886424494394, [0.00006345858247833975, 0.00007730624632295466, -0.0003343230608325527]),
        (-0.0036241410504134763, [0.00006384479438235569, 0.00007781947370829421, -0.0003366677295247797]),
    ),
    (
        atv.scf.D3Zero,
        (-0.0025850265460220763, [0.00003519712673932613, 0.00006616280076259388, -0.0002644932323586413]),
        (-0.0025782811719411575, [0.000035583338643342075, 0.00006667602814793343, -0.0002668379010508684]),
    ),
]


def _frame(numbers, xyz):
    atoms = dict(zip("xyz", np.asarray(xyz, dtype=float).T, strict=True))
    atoms["atomic_number"] = np.asarray(numbers, dtype=np.uint32)
    return molpy.Frame({"atoms": atoms}, meta={"units_style": "electron"}, box=molpy.Box.cube(200))


def _driver(potential, cutoff=60, skin=0.3):
    driver = atv.Evaluate(units="electron")
    driver.set_neighbor(atv.neighbor.NeighborList(cutoff, skin))
    return driver.set_evaluator(potential)


def _result(driver, frame):
    driver.run(frame)
    return frame.meta["energy"], np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])


@pytest.mark.parametrize("potential,off,on", _PINS)
def test_molecular_atm_scale(potential, off, on):
    frame = _frame(_Z, _XYZ)
    base, forces = _result(_driver(potential()), frame)
    assert base == pytest.approx(off[0], abs=1e-10, rel=0)
    np.testing.assert_allclose(forces[-1], off[1], atol=1e-9, rtol=0)
    term = potential(s9=0.25)
    assert term.s9 == 0.25
    with pytest.raises(AttributeError):
        term.s9 = 2
    energy, f = _result(_driver(term), frame)
    assert energy - base == pytest.approx(0.25 * (on[0] - off[0]), abs=1e-10, rel=0)
    np.testing.assert_allclose(f[-1] - forces[-1], 0.25 * np.subtract(on[1], off[1]), atol=1e-9, rtol=0)


@pytest.mark.parametrize("potential", [atv.scf.D3BJ, atv.scf.D3Zero])
def test_atm_dimer_has_no_increment(potential):
    frame = _frame([6, 8], [[0, 0, 0], [5.1, 0.1, 0.2]])
    e, f = _result(_driver(potential()), frame)
    assert e < 0
    energy, forces = _result(_driver(potential(s9=1)), frame)
    assert energy == e
    np.testing.assert_array_equal(forces, f)


@pytest.mark.parametrize("potential", [atv.scf.D3BJ, atv.scf.D3Zero])
def test_atm_requires_finite_nonnegative_scale_and_list_coverage(potential):
    for bad in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="finite"):
            potential(s9=bad)
    frame = _frame(_Z, _XYZ)
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        atv.Evaluate(units="electron").set_evaluator(potential(s9=1)).run(frame)
    with pytest.raises(RuntimeError, match="cutoff"):
        _driver(potential(cn_cutoff=10, pair_cutoff=20, s9=1), 39.9).run(frame)


@pytest.mark.parametrize("potential", [atv.scf.D3BJ, atv.scf.D3Zero])
def test_atm_closing_edge_and_moved_frame(potential):
    # Both shorter edges survive. The long edge straddles several cell bins.
    driver = _driver(potential(pair_cutoff=2, s9=1), 40)
    frame = _frame([6, 7, 8], [[0, 2, 0], [-20, 0, 0], [19.99, 0, 0]])
    energy, forces = _result(driver, frame)
    assert energy < 0
    np.asarray(frame["atoms"]["x"])[2] = 20.01
    outside, force = _result(driver, frame)
    assert outside == 0
    np.testing.assert_array_equal(force, 0)
    permuted = _frame([8, 6, 7], [[19.99, 0, 0], [0, 2, 0], [-20, 0, 0]])
    again, force = _result(driver, permuted)
    assert again == pytest.approx(energy, rel=1e-11, abs=0)
    np.testing.assert_allclose(force, forces[[2, 0, 1]], rtol=1e-11, atol=1e-24)


@pytest.mark.parametrize("potential", [atv.scf.D3BJ, atv.scf.D3Zero])
@pytest.mark.parametrize("cutoff,skin", [(40, 0.3), (40.1, 0)])
def test_atm_inclusive_edge_and_positive_scale(potential, cutoff, skin):
    # simple-dftd3 1.7.0, dftd3_get_dispersion for this CNO triangle,
    # PBE with s9=1 and hard cutoffs 2/40/40 Bohr. No pair term survives.
    frame = _frame([6, 7, 8], [[0, 2, 0], [-20, 0, 0], [20, 0, 0]])
    for scale in (1, 1e-17):
        driver = _driver(potential(pair_cutoff=2, s9=scale), cutoff, skin)
        for x in (20, 20.01, 20):
            np.asarray(frame["atoms"]["x"])[2] = x
            energy, forces = _result(driver, frame)
            if x > 20:
                assert energy == 0
                np.testing.assert_array_equal(forces, 0)
            else:
                assert energy / scale == pytest.approx(-6.083784578619787e-11, rel=1e-11, abs=0)
                assert forces[1, 0] / scale == pytest.approx(1.3459612905745287e-11, rel=1e-11, abs=0)


@pytest.mark.parametrize("potential", [atv.scf.D3BJ, atv.scf.D3Zero])
def test_atm_rejects_exclusive_list_boundary(potential):
    frame = _frame([6, 7, 8], [[0, 2, 0], [-20, 0, 0], [20, 0, 0]])
    with pytest.raises(RuntimeError, match="skin"):
        _driver(potential(pair_cutoff=2, s9=1), 40, 0).run(frame)
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        atv.Evaluate(units="electron").set_evaluator(potential(s9=1e-17)).run(frame)


@pytest.mark.parametrize("potential,off,on", _PINS)
def test_d3_wrapped_coordinates_and_multiple_images(potential, off, on):
    # A box smaller than twice the cutoff lists several images of each pair.
    # Both scales must still recover the isolated simple-dftd3 pins above.
    for scale, (energy, forces) in enumerate((off, on)):
        frame = _frame(_Z, _XYZ)
        frame.box = molpy.Box.cube(35)
        e, f = _result(_driver(potential(s9=scale)), frame)
        assert e == pytest.approx(energy, abs=1e-10, rel=0)
        np.testing.assert_allclose(f[-1], forces, atol=1e-9, rtol=0)
