"""Cubic Lennard-Jones through the public evaluator and MD slots."""

import atomiverse as atv
import numpy as np
import pytest
from test_pair_sdk import _evaluate


def _pair(override):
    row = atv.potentials.pair.LJTypeCoeff
    rows = [row(0, 0, 0.8, 0.8), row(1, 1, 1.2, 1.25)]
    if override:
        rows.append(row(1, 0, 0.93, 1.32))
    return atv.potentials.pair.LJCubic(rows)


# LAMMPS 22 Jul 2025 (2025.7.22.4.0), periodic 12 x 13 x 14, units lj,
# unit masses, zero velocities, pair_style lj/cubic, pair_modify mix geometric.
# Coefficients above with type IDs incremented by one. neighbor 0.3 bin,
# thermo_modify norm no, run 0. pe = epair, f by tag, vol*p{xx,yy,zz,xy,xz,yz}.
@pytest.mark.parametrize(
    "override,energy,forces,virial",
    [
        (
            False,
            -1.9053744932746808,
            [
                2.2120193833852495,
                0.5849968617217189,
                0.47530995014889743,
                -3.270374365552292,
                2.3676247599665556,
                0.467319879137437,
                -1.7026168138992248,
                -2.439939423955173,
                0.4410293052001513,
                2.760971796066267,
                -0.5126821977331011,
                -1.3836591344864857,
            ],
            [
                -6.292954064621366,
                -3.8511071973275324,
                -1.1617603423624594,
                0.3219741772799026,
                1.2908273475800294,
                -1.1876102641549133,
            ],
        ),
        (
            True,
            0.2987944929587405,
            [
                -28.693086209278782,
                -6.3216678080567785,
                -5.22346610295326,
                30.27062650833095,
                -16.50281171732636,
                1.7178779362565146,
                2.2948959584474165,
                25.156240707160556,
                2.6763316487577207,
                -3.8724362574995834,
                -2.331761181777416,
                0.8292565179390249,
            ],
            [
                39.80298423655355,
                31.03827163055646,
                2.715467008846669,
                7.62005479848842,
                4.819804310299699,
                5.997332026009647,
            ],
        ),
    ],
)
def test_periodic_crosses(override, energy, forces, virial):
    pair = _pair(override)
    xyz = [[11.60, 4, 4.10], [0.81, 4.32, 4.36], [0.68, 5.58, 4.61], [11.42, 5.47, 5.19]]
    frame = _evaluate(xyz, [0, 1, 0, 1], pair)
    for key in ("energy", "energy_pair"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    atoms = frame["atoms"]
    actual = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    np.testing.assert_allclose(actual.ravel(), forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


# Same input. Dimer rows give override, separation, pe, first fx and vol*pxx.
@pytest.mark.parametrize(
    "override,r,energy,force,xx",
    [
        (False, 1.1324541048364252, -0.9771682839528033, 0.5098183839194519, -0.5773459215906558),  # core
        (False, 1.2432106051995482, -0.7740039284936097, 2.347903900366792, -2.918939028925379),  # left
        (False, 1.244455060259808, -0.7710819782015685, 2.3480115578892877, -2.921994864763839),  # join
        (False, 1.2456995153200676, -0.768159989553126, 2.3479965722421148, -2.9248981920151826),  # right
        (False, 1.490753457602895, -0.24096311818798982, 1.761008668416965, -2.6252297613112603),  # tail
        (False, 1.7196813363965218, -0.0014213437069417604, 0.16267687500145445, -0.27975238580331113),  # inside
        (False, 1.7370518549459817, 0, 0, 0),  # edge
        (False, 1.7544223734954416, 0, 0, 0),  # outside
        (True, 1.4948394183840812, -0.9275059292997299, 0.3665969883038109, -0.5480036287774245),  # core
        (True, 1.6410379988634034, -0.7346669399411055, 1.6883159294570194, -2.770590594325354),  # left
        (True, 1.6426806795429463, -0.7318934911242607, 1.6883933431493456, -2.773491124260354),  # join
        (True, 1.6443233602224891, -0.7291200059003909, 1.6883825673646848, -2.776246896510172),  # right
        (True, 1.9677945640358212, -0.228716715976331, 1.266295007362009, -2.491808431952661),  # tail
        (True, 2.269979364043409, -0.001349107147060264, 0.11697666134305297, -0.2655346073234246),  # inside
        (True, 2.292908448528696, 0, 0, 0),  # edge
        (True, 2.3158375330139833, 0, 0, 0),  # outside
    ],
)
@pytest.mark.parametrize("types", [[0, 1], [1, 0]])
def test_cross_radius(override, r, energy, force, xx, types):
    frame = _evaluate([[0, 3, 4], [r, 3, 4]], types, _pair(override))
    for key in ("energy", "energy_pair"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    atoms = frame["atoms"]
    np.testing.assert_allclose(atoms["fx"][np.argsort(atoms["tag"])], [force, -force], rtol=1e-8, atol=0)
    for key in ("fy", "fz"):
        np.testing.assert_array_equal(atoms[key], 0)
    np.testing.assert_allclose(frame.meta["stress"], [xx, 0, 0, 0, 0, 0], rtol=1e-8, atol=0)


def test_uniform_parameters():
    pair = atv.potentials.pair.LJCubic(0, 1.25, special=(0, 0.5, 1))
    assert (pair.epsilon, pair.sigma) == (0, 1.25)
    assert pair.special == [0, 0.5, 1]
    (row,) = pair.coeffs
    assert (row.type_i, row.type_j, row.epsilon, row.sigma, row.cutoff) == (0, 0, 0, 1.25, None)
    for name in ("epsilon", "sigma", "coeffs", "special"):
        with pytest.raises(AttributeError):
            setattr(pair, name, getattr(pair, name))


@pytest.mark.parametrize("override", [False, True])
def test_typed_parameters_before_mixing(override):
    pair = _pair(override)
    assert pair.epsilon is pair.sigma is None
    assert pair.special == [1, 1, 1]
    expected = [(0, 0, 0.8, 0.8, None), (1, 1, 1.2, 1.25, None)]
    if override:
        expected.append((1, 0, 0.93, 1.32, None))
    assert [(r.type_i, r.type_j, r.epsilon, r.sigma, r.cutoff) for r in pair.coeffs] == expected
    pair.coeffs.clear()
    assert len(pair.coeffs) == len(expected)


def test_md_registration_and_radius():
    pair = _pair(True)
    assert pair.cutoff == pytest.approx(2.292908448528696, abs=1e-14)
    with pytest.raises(AttributeError):
        pair.cutoff = 1
    atv.md.MD(device="cpu", units="lj").set_evaluator(pair)
    atv.Evaluate(device="cpu", units="lj").set_evaluator(atv.potentials.pair.LJCubic(1, 1, special=(0, 0, 0.5)))
