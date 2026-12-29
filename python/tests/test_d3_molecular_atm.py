"""Isolated D3 through Evaluate, in electron units."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF", "ATV_BUILD_POTENTIALS")

import atomiverse as atv

# simple-dftd3 1.7.0, dftd3_get_dispersion, isolated PBE, alpha=14.
# Hard cutoffs (pair, ATM, coordination) = (60, 40, 40) Bohr. Each pair
# gives E [Ha] and -gradient [Ha/Bohr] for s9=0, then s9=1.
_Z = [6, 7, 8, 1, 6, 8]
_XYZ = np.array(
    [[0, 0, 0], [3.52, 0.24, -0.15], [1.23, 5.04, 0.81], [-2.48, 0.16, 0.31], [5.2, 5.7, 2.1], [1.2, 1.4, 5.3]]
)
_PINS = [
    (
        atv.scf.D3BJ,
        (
            -0.003630886424494394,
            np.array(
                [
                    [0.0002599306955149781, 0.00006627816633673362, 0.000050815634562577974],
                    [0.0006157861084436613, 0.00027127672784675003, 0.00013193045830332044],
                    [0.000017244184402275072, -0.0002302240864224101, 0.00004289538617786595],
                    [-0.0007414165397405154, 0.00010741872692828994, 0.00014381877902623906],
                    [-0.00021500303109873872, -0.0002920557810123182, -0.000035137197237450716],
                    [0.00006345858247833975, 0.00007730624632295466, -0.0003343230608325527],
                ]
            ),
        ),
        (
            -0.0036241410504134763,
            np.array(
                [
                    [0.0002594377087495303, 0.00006724007597024138, 0.00005178045359988722],
                    [0.0006134635780373905, 0.00027265769608199406, 0.00013311060295269128],
                    [0.000018034754298606266, -0.00023252638121651353, 0.00004359714780830287],
                    [-0.0007396384401806817, 0.00010693791473568802, 0.00014333684787455825],
                    [-0.000215142395287201, -0.0002921287792797042, -0.00003515732271065988],
                    [0.00006384479438235569, 0.00007781947370829421, -0.0003366677295247797],
                ]
            ),
        ),
    ),
    (
        atv.scf.D3Zero,
        (
            -0.0025850265460220763,
            np.array(
                [
                    [0.00008596491866302105, -0.00015236408649888913, -0.00002498210112884987],
                    [0.00034497043799562723, 0.00011721418211055047, 0.00008928026439867472],
                    [-0.000168199304153742, 0.0000033375249536589273, 0.000016265139380146386],
                    [-0.00032055291051036425, 0.00012441196023146574, 0.0001336755995729704],
                    [0.000022619731266131787, -0.00015876238155937989, 0.000050254330135699645],
                    [0.00003519712673932613, 0.00006616280076259388, -0.0002644932323586413],
                ]
            ),
        ),
        (
            -0.0025782811719411575,
            np.array(
                [
                    [0.0000854719318975735, -0.00015140217686538136, -0.00002401728209154064],
                    [0.0003426479075893564, 0.00011859515034579449, 0.00009046040904804557],
                    [-0.00016740873425741078, 0.0000010352301595554923, 0.000016966901010583302],
                    [-0.0003187748109505306, 0.0001239311480388638, 0.0001331936684212896],
                    [0.00002248036707766949, -0.00015883537982676587, 0.00005023420466249048],
                    [0.000035583338643342075, 0.00006667602814793343, -0.0002668379010508684],
                ]
            ),
        ),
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
def test_molecular_atm_totals_and_increments(potential, off, on):
    frame = _frame(_Z, _XYZ)
    base, forces = _result(_driver(potential()), frame)
    assert base == pytest.approx(off[0], abs=1e-10, rel=0)
    np.testing.assert_allclose(forces, off[1], atol=1e-9, rtol=0)
    for scale in (0.0, 0.25, 1.0):
        term = potential(s9=scale)
        assert term.s9 == scale
        with pytest.raises(AttributeError):
            term.s9 = 2
        energy, f = _result(_driver(term), frame)
        delta = scale * (on[0] - off[0])
        df = scale * (on[1] - off[1])
        assert energy == pytest.approx(off[0] + delta, abs=1e-10, rel=0)
        assert energy - base == pytest.approx(delta, abs=1e-10, rel=0)
        np.testing.assert_allclose(f, off[1] + df, atol=1e-9, rtol=0)
        np.testing.assert_allclose(f - forces, df, atol=1e-9, rtol=0)
        if scale == 0:
            assert energy == base
            np.testing.assert_array_equal(f, forces)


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
        np.testing.assert_allclose(f, forces, atol=1e-9, rtol=0)
