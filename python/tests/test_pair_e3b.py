"""Explicit three-body water correction through the local drivers."""

import math

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

# LAMMPS 2025-07-22 (2025.7.22.4.0), real units, periodic 20 x 22 x 24,
# hybrid/overlay zero 6.166772 e3b 1, pair_coeff * * e3b preset YEAR neigh 32,
# neighbor 1.2 bin, newton on, run 0. Ordered as pe (= evdwl), compute pair
# e3b, gather_atoms f by ID, pressure NULL pair times volume / nktv2p.
PINS = {
    2011: (
        1.7947349738242409,
        [1.9618995343873702, 0.2515729931628381, -2.9687475560655874, 2.5500100023396204],
        [
            -2.0363371717738867,
            -1.4706851943136472,
            -0.3148874279763475,
            -0.5337015648865399,
            0.14839129386274563,
            0.15578762455435127,
            0.11170137548243816,
            0.15394803314144595,
            0.07263786819340741,
            5.722096079147402,
            -4.500792824471602,
            -2.505620997404755,
            -0.13626975765839422,
            0.07997103665537664,
            -0.017736989247127268,
            -0.5071236890797022,
            0.12192517991578611,
            0.23938414759657983,
            -2.460655453259035,
            5.377344350075012,
            2.347642501058301,
            -0.12506215780992547,
            0.0015546109443759226,
            0.022790305447057846,
            -0.034647660162356334,
            0.0883435141905076,
            0.0000029677785318149574,
        ],
        [
            10.691134554325407,
            11.857173145486424,
            2.200128894606122,
            -4.273467599361323,
            -3.152472073391015,
            4.960582667803504,
        ],
    ),
    2015: (
        0.376613323487662,
        [0.3783484414974366, 0.021616514277611108, -0.6535796919706277, 0.6302280596832421],
        [
            -0.4075576336220885,
            -0.2976225031794521,
            -0.0669470836475798,
            -0.15111116213457362,
            0.01670712756317888,
            0.03561304682701332,
            0.026036805669286477,
            0.039262359256568055,
            0.018522780167617162,
            1.1915007311647074,
            -0.8905173368617489,
            -0.5119479115058782,
            -0.030340352185996317,
            0.021285636290120313,
            -0.0034056218151867694,
            -0.09563399997434685,
            0.018950453452323726,
            0.04309430472758112,
            -0.48093426333585954,
            1.0300810563344862,
            0.4522498459115612,
            -0.041841063899706016,
            0.03866815955267611,
            0.03273221691873368,
            -0.010119061681422993,
            0.02318504759184744,
            0.00008842241613825482,
        ],
        [
            2.220100083512724,
            2.3437287216223894,
            0.45303130702282596,
            -0.8389403713333634,
            -0.651040598864679,
            0.9898390188265147,
        ],
    ),
}


def waters(d=1.93, offset=0.37, rows=None, units="real", tagged=True):
    b = 0.9572
    c = b * math.cos(math.radians(104.52))
    s = b * math.sin(math.radians(104.52))
    box = [20.0, 22.0, 24.0]
    xyz = []
    for o, u, v in [
        ((19.65, 7.0, 8.0), (b, 0, 0), (c, s, 0)),
        ((0.6072 + d, 7 + offset, 8 - 0.7 * offset), (0, 0, b), (-s, 0, c)),
        ((1.14, 9.43, 8.71), (0, -b, 0), (0, -c, -s)),
    ]:
        xyz.extend((o + np.array([(0, 0, 0), u, v])) % box)
    if rows is None:
        rows = np.arange(9)
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box.from_lengths_tilts(box, [0.0, 0.0, 0.0])
    atoms = molpy.Block()
    if tagged:
        atoms.insert("tag", np.arange(1, 10, dtype=np.int32)[rows])
    atoms.insert("type_id", np.array([1, 2, 2] * 3, dtype=np.uint64)[rows])
    atoms.insert("mass", np.array([15.9994, 1.008, 1.008] * 3)[rows])
    for axis, values in zip("xyz", np.array(xyz)[rows].T, strict=True):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms
    return frame


def forces(frame):
    atoms = frame["atoms"]
    return np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])[np.argsort(atoms["tag"])].ravel()


def evaluate(frame, term, units="real"):
    driver = atv.Evaluate(device="cpu", units=units)
    driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff(), 1.2))
    driver.set_evaluator(term)
    driver.run(frame)


# Preset coefficients from Tainter et al., doi:10.1063/1.3587053 and 10.1021/acs.jctc.5b00117.
@pytest.mark.parametrize(
    "preset, values",
    [
        (2011, (1745.7, -4565, 7606.8, 2349000, 1.907, 4.872, 5, 5.2, 5.2, 0.966772)),
        (2015, (150, -1005, 1880, 453000, 1.907, 4.872, 5, 5.2, 5.2, 0.966772)),
        (None, (1, -2, 3, 4, 0.5, 0.6, 4.1, 4.7, 5.3, 0.98)),
    ],
)
def test_constructor_read_only_inputs(preset, values):
    term = atv.potentials.pair.E3B(3, 7, *(values if preset is None else (preset,)))
    assert (term.type_O, term.type_H, term.preset) == (3, 7, preset)
    names = ("ea", "eb", "ec", "e2", "k3", "k2", "rs", "rc3", "rc2", "bond_bound")
    assert tuple(getattr(term, name) for name in names) == pytest.approx(values, rel=1e-15, abs=0)
    for name in ("type_O", "type_H", "preset", *names):
        with pytest.raises(AttributeError):
            setattr(term, name, 1)


@pytest.mark.parametrize("year", [2011, 2015])
@needs_neighbor
def test_run_periodic_trimer(year):
    frame = waters(rows=[2, 0, 5, 7, 8, 1, 4, 3, 6])
    term = atv.potentials.pair.E3B(1, 2, preset=year)
    evaluate(frame, term)
    energy, terms, force, virial = PINS[year]
    np.testing.assert_allclose([frame.meta["energy"], frame.meta["energy_pair"]], energy, rtol=1e-8, atol=0)
    np.testing.assert_allclose(
        [term.two_body_energy, term.donor_energy, term.chain_energy, term.acceptor_energy], terms, rtol=1e-8, atol=0
    )
    np.testing.assert_allclose(forces(frame), force, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


# Same deck as PINS. Move the second oxygen along +x relative to H1,
# which probes the derivative of the cubic switch including both endpoints.
@pytest.mark.parametrize(
    "distance, fx",
    [
        (4.99999, 0.00032068396758221194),
        (5, 0.00032067962770092513),
        (5.00001, 0.0003210951563805914),
        (5.09999, 0.0017763019738289037),
        (5.1, 0.0017762332788756113),
        (5.10001, 0.0017761645509369439),
        (5.19999, -0.0001575268596407952),
        (5.2, -0.00015781073007671665),
        (5.20001, -0.00015780839020345362),
    ],
)
@needs_neighbor
def test_run_switched_contact(distance, fx):
    frame = waters(distance, offset=0)
    evaluate(frame, atv.potentials.pair.E3B(1, 2, 2015))
    assert forces(frame)[3] == pytest.approx(fx, rel=1e-8, abs=0)


@pytest.mark.parametrize("index", range(4))
@needs_neighbor
def test_run_isolated_coefficient(index):
    # Explicit coefficients in eV reproduce the corresponding real-unit pin.
    frame = waters(units="metal")
    coeff = np.zeros(4)
    coeff[index] = [453000, 150, -1005, 1880][index] / 96.48533212331002
    term = atv.potentials.pair.E3B(1, 2, *coeff[1:], coeff[0], 1.907, 4.872, 5.0, 5.2, 5.2, 0.966772)
    evaluate(frame, term, "metal")
    assert frame.meta["energy"] == pytest.approx(PINS[2015][1][index] * 4.184 / 96.48533212331002, rel=1e-8, abs=0)


@needs_neighbor
def test_run_preset_in_metal():
    frame = waters(units="metal")
    term = atv.potentials.pair.E3B(1, 2, 2015)
    evaluate(frame, term, "metal")
    assert (term.ea, term.eb, term.ec, term.e2) == (150, -1005, 1880, 453000)
    scale = 4.184 / 96.48533212331002
    assert frame.meta["energy"] == pytest.approx(PINS[2015][0] * scale, rel=1e-8, abs=0)
    np.testing.assert_allclose(forces(frame), np.array(PINS[2015][2]) * scale, rtol=1e-8, atol=0)


@needs_neighbor
def test_run_dimer_subtraction_and_reuse():
    term = atv.potentials.pair.E3B(1, 2, 2015)
    driver = (
        atv.Evaluate(units="real")
        .set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff(), 1.2))
        .set_evaluator(term)
    )
    dimer_energy = 0.0
    for start in (0, 3, 6):
        frame = waters(rows=np.delete(np.arange(9), np.arange(start, start + 3)))
        driver.run(frame)
        dimer_energy += frame.meta["energy"]
        assert term.donor_energy == term.chain_energy == term.acceptor_energy == 0
        np.testing.assert_array_equal(forces(frame).reshape(-1, 3)[[1, 2, 4, 5]], 0.0)
    frame = waters()
    driver.run(frame)
    assert frame.meta["energy"] - dimer_energy == pytest.approx(sum(PINS[2015][1][1:]), rel=1e-8, abs=0)
    frame["atoms"].insert("tag", np.array([1, 3, 2, 4, 5, 6, 7, 8, 9], dtype=np.int32))
    driver.run(frame)
    expected = np.reshape(PINS[2015][2], (-1, 3))[[0, 2, 1, 3, 4, 5, 6, 7, 8]]
    np.testing.assert_allclose(forces(frame), expected.ravel(), rtol=1e-8, atol=0)


@needs_neighbor
def test_run_counts_distinct_periodic_partners():
    # Two partner images at ±4 Å per oxygen. With unit weights, each centre
    # has 2 double donations, 2 × 2 × 2 chains and 2 × 2 double acceptances.
    frame = waters(rows=np.arange(6))
    frame.box = molpy.Box.from_lengths_tilts([8.0, 22.0, 24.0], [0.0, 0.0, 0.0])
    xyz = np.array([[1.0, 7, 8], [1, 7.9, 8], [1, 7, 8.9], [5, 7, 8], [5, 7.9, 8], [5, 7, 8.9]])
    for axis, values in zip("xyz", xyz.T, strict=True):
        frame["atoms"].insert(axis, values.copy())
    term = atv.potentials.pair.E3B(1, 2, 1, 1, 1, 1, 0, 0, 5, 5.2, 5.2, 1)
    evaluate(frame, term)
    assert (term.two_body_energy, term.donor_energy, term.chain_energy, term.acceptor_energy) == (2, 4, 16, 8)


@needs_neighbor
def test_run_additive_to_tip4p():
    base = atv.potentials.pair.LJCutTip4pCut(1, 2, 0.15, 0.9572, math.radians(104.52), 0.155, 3.15365, 7.0)
    results = []
    for extra in (False, True):
        frame = waters()
        frame["atoms"].insert("charge", np.tile([-1.04, 0.52, 0.52], 3))
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(base.neighbor_cutoff(), 1.2))
        driver.set_evaluator(base)
        if extra:
            driver.set_evaluator(atv.potentials.pair.E3B(1, 2, 2015))
        driver.run(frame)
        results.append(np.r_[frame.meta["energy"], forces(frame), frame.meta["stress"]])
    e, _, f, w = PINS[2015]
    np.testing.assert_allclose(results[1] - results[0], np.r_[e, f, w], rtol=1e-8, atol=0)


@needs("ATV_BUILD_MD")
def test_md_initial_forces():
    frame = waters()
    driver = atv.md.MD(dt=1.0, device="cpu", units="real")
    term = atv.potentials.pair.E3B(1, 2, 2015)
    driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff(), 1.2))
    driver.set_evaluator(term)
    del term
    driver.run(frame, 0)
    np.testing.assert_allclose(forces(frame), PINS[2015][2], rtol=1e-8, atol=0)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("tag", 12, "hydrogen missing"),
        ("tag", 2, "duplicate|unique"),
        ("type_id", 3, "incorrect atom type"),
        ("z", 9.9, "bond_bound"),
    ],
)
@needs_neighbor
def test_run_requires_valid_partners(field, value, message):
    frame = waters()
    values = np.array(frame["atoms"][field])
    values[2] = value
    frame["atoms"].insert(field, values)
    with pytest.raises(RuntimeError, match=message):
        evaluate(frame, atv.potentials.pair.E3B(1, 2, 2015))


@needs_neighbor
def test_run_requires_explicit_tags():
    with pytest.raises(ValueError, match=r"atoms\.tag"):
        evaluate(waters(tagged=False), atv.potentials.pair.E3B(1, 2, 2015))


@pytest.mark.parametrize("cutoff", [None, pytest.param(6.0, marks=needs_neighbor)])
def test_build_requires_neighbor_coverage(cutoff):
    driver = atv.Evaluate(units="real")
    if cutoff:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 1.2))
    driver.set_evaluator(atv.potentials.pair.E3B(1, 2, 2015))
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        driver.build()
