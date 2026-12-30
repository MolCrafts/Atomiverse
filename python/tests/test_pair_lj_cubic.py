"""Cubic Lennard-Jones through the public evaluator slots."""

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
def test_periodic_cross_override():
    energy = 0.2987944929587405
    forces = [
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
    ]
    virial = [
        39.80298423655355,
        31.03827163055646,
        2.715467008846669,
        7.62005479848842,
        4.819804310299699,
        5.997332026009647,
    ]
    pair = _pair(True)
    xyz = [[11.60, 4, 4.10], [0.81, 4.32, 4.36], [0.68, 5.58, 4.61], [11.42, 5.47, 5.19]]
    frame = _evaluate(xyz, [0, 1, 0, 1], pair)
    for key in ("energy", "energy_pair"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    atoms = frame["atoms"]
    actual = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    np.testing.assert_allclose(actual.ravel(), forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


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
