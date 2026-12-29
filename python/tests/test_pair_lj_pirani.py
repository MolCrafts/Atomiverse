"""Improved Lennard-Jones energy, force and extensive pair virial."""

import atomiverse as atv
import molpy
import numpy as np
import pytest


def _frame(xyz, types):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(24.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for axis, col in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, col.copy())
    atoms.insert("type_id", np.array(types, dtype=np.uint64))
    atoms.insert("tag", np.arange(1, len(types) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(types)))
    frame["atoms"] = atoms
    return frame


def _check(frame, pair, energy, forces, virial):
    sim = atv.Evaluate(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
    sim.set_evaluator(pair)
    sim.run(frame)
    atoms = frame["atoms"]
    f = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    got = np.r_[
        frame.meta["energy"], frame.meta["energy_pair"], f[np.argsort(atoms["tag"])].ravel(), frame.meta["stress"]
    ]
    np.testing.assert_allclose(got, np.r_[energy, energy, forces, virial], rtol=1e-8, atol=0)


# LAMMPS 22 Jul 2025 (2025.7.22.4.0), units lj, periodic 24 cube, mass 1,
# pair_style lj/pirani 9, pair_coeff rows below with type IDs +1, neighbor 0.3 bin,
# thermo_modify norm no, run 0. pe = epair, fx fy fz by ID, volume times
# compute pressure NULL pair (xx yy zz xy xz yz). Shifting changes only pe and epair.
@pytest.mark.parametrize("shift, energy", [(False, -2.029040269719176), (True, -1.8486228108546552)])
def test_typed_periodic_pair(shift, energy):
    frame = _frame([(0.25, 4, 5), (23.25, 4.375, 5.125), (1.375, 4.25, 4.625), (0.5, 5.375, 5.625)], [0, 1, 0, 1])
    pair = atv.potentials.pair.LJPirani(
        {
            (0, 0): [4, 8, 6, 1, 1.25],
            (1, 0): [3.5, 7.25, 4.5, 1.1, 0.85, 2.1],
            (1, 1): [4, 6, 6, 1.05, 1.4, 3.5],
        },
        9,
        shift=shift,
    )
    assert pair.cutoff == 9
    _check(
        frame,
        pair,
        energy,
        [
            3.7250409477979467,
            1.0122506182753128,
            -0.6459662285522936,
            -0.5429656977223941,
            0.6689626721741919,
            0.27579329191943064,
            -2.8562172752180106,
            -0.3159487726776605,
            1.1231995308190925,
            -0.3258579748575421,
            -1.3652645177718439,
            -0.7530265941862295,
        ],
        [
            -2.7517432306122553,
            -1.7053649030403766,
            -0.8573672839336233,
            -1.3657211708795172,
            0.7995495317054919,
            -0.6511891998315054,
        ],
    )


# Same run 0 deck, one type, no shift. The displacement crosses the x face.
@pytest.mark.parametrize(
    "r, energy, first, virial",
    [
        (
            0.87,
            0.6059224185535221,
            [12.095113618503955, -18.14267042775602, -36.28534085551204],
            [
                3.006499670885205,
                6.764624259491881,
                27.058497037967555,
                -4.509749506327921,
                -9.019499012655842,
                13.529248518983762,
            ],
        ),
        (
            0.9999,
            -1.2499995497148921,
            [0.0025738726589904786, -0.003860808988485698, -0.007721617976971396],
            [
                0.0007353186490641695,
                0.001654466960394365,
                0.00661786784157746,
                -0.001102977973596249,
                -0.002205955947192498,
                0.00330893392078873,
            ],
        ),
        (
            1.0001,
            -1.2499995502848924,
            [-0.00256898694384246, 0.00385348041576369, 0.00770696083152738],
            [
                -0.000734069669296241,
                -0.0016516567559165423,
                -0.006606627023666166,
                0.0011011045039443614,
                0.0022022090078887228,
                -0.0033033135118330846,
            ],
        ),
        (
            1.45,
            -0.210391537252408,
            [-0.2675842022038176, 0.40137630330572616, 0.8027526066114523],
            [
                -0.11085631234158166,
                -0.24942670276855858,
                -0.9977068110742334,
                0.16628446851237236,
                0.3325689370247447,
                -0.49885340553711716,
            ],
        ),
        (
            4.75,
            -0.00011590830087933309,
            [-0.00004266463898605264, 0.00006399695847907893, 0.00012799391695815786],
            [
                -0.00005790201005250003,
                -0.00013027952261812498,
                -0.0005211180904724998,
                0.00008685301507875002,
                0.00017370603015750004,
                -0.00026055904523624996,
            ],
        ),
        (
            8.0,
            -0.00000487926394440407,
            [-0.0000010534160403477825, 0.0000015801240605216746, 0.0000031602481210433492],
            [
                -0.0000024078080922235017,
                -0.000005417568207502885,
                -0.00002167027283001154,
                0.0000036117121383352546,
                0.000007223424276670509,
                -0.00001083513641500577,
            ],
        ),
    ],
)
def test_uniform_oblique_pair(r, energy, first, virial):
    frame = _frame([(0.125, 3, 4), ((0.125 - 2 * r / 7) % 24, 3 + 3 * r / 7, 4 + 6 * r / 7)], [0, 0])
    pair = atv.potentials.pair.LJPirani(4, 8, 6, 1, 1.25, 9)
    _check(frame, pair, energy, np.r_[first, -np.array(first)], virial)


@pytest.mark.parametrize("r, energy", [(1, -1.25), (9, 0), (9.125, 0)])
def test_axial_minimum_and_cutoff(r, energy):
    frame = _frame([(2, 3, 4), (2 + r, 3, 4)], [0, 0])
    pair = atv.potentials.pair.LJPirani(4, 8, 6, 1, 1.25, 9)
    _check(frame, pair, energy, np.zeros(6), np.zeros(6))


def test_local_md_at_step_zero():
    frame = _frame([(2, 3, 4), (3, 3, 4)], [0, 0])
    sim = atv.md.MD(device="cpu", units="lj", dt=1e-5)
    sim.set_neighbor(atv.neighbor.NeighborList(9, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJPirani(4, 8, 6, 1, 1.25, 9))
    sim.run(frame, 0)
    assert frame.meta["energy"] == -1.25
    np.testing.assert_array_equal(frame["atoms"]["fx"], 0.0)


def test_table_requires_cross_terms():
    with pytest.raises(ValueError, match="cross"):
        atv.potentials.pair.LJPirani({(0, 0): [4, 8, 6, 1, 1], (1, 1): [4, 6, 6, 1, 1]}, 3)


def test_cutoff_is_read_only():
    pair = atv.potentials.pair.LJPirani({(0, 0): [4, 6, 6, 1, 1, 4]}, 3)
    assert pair.cutoff == 4
    with pytest.raises(AttributeError):
        pair.cutoff = 1


def test_uniform_settings_are_read_only():
    pair = atv.potentials.pair.LJPirani(4, 8, 6, 3.8, 0.0104, 8.5)
    assert pair.coeffs == {(0, 0): [4, 8, 6, 3.8, 0.0104, 8.5]}
    assert pair.shift is False
    assert pair.special == [1, 1, 1]
    with pytest.raises(AttributeError):
        pair.coeffs = {}
    with pytest.raises(AttributeError):
        pair.shift = True
    with pytest.raises(AttributeError):
        pair.special = [0, 0, 0]


def test_typed_settings_are_independent_copies():
    coeffs = {(0, 0): [4, 8, 6, 1, 1], (1, 0): [3.5, 7.25, 4.5, 1.1, 0.85, 4.2], (1, 1): [4, 6, 6, 1, 1]}
    pair = atv.potentials.pair.LJPirani(coeffs, 3, shift=True, special=(0, 0.25, 0.5))
    pair.coeffs[1, 0][5] = 9
    pair.special[0] = 1
    assert pair.coeffs[1, 0] == coeffs[1, 0]
    assert pair.coeffs[0, 0] == [*coeffs[0, 0], 3]
    assert pair.cutoff == 4.2
    assert pair.shift is True
    assert pair.special == [0, 0.25, 0.5]
