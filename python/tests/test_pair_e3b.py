"""Explicit three-body water correction through the local drivers."""

import math

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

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


def waters(d=1.93, offset=0.37, rows=None, units="real"):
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


@pytest.mark.parametrize("year", [2011, 2015])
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
