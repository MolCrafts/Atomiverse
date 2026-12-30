"""Ordered cross couplings through the public classical drivers."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, molecular, periodic
# cube 10, pair_style zero 3.5, angle_style cross, type 1 on tags 1 2 3.
# run 0, thermo_modify norm no. Rows in this order hold pe=eangle,
# gather_atoms f (tag order), volume * compute pressure NULL angle (Voigt).
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_cross.npy")
# Endpoint coordinates around (0.25, 9.75, 0.5) and angle_coeff (degrees).
# From base distances (1.21, 1.58, 2.03), change just one to 1.31, 1.69 or 2.17.
_COEFF = (3.25, -1.75, 2.625, 1.05, 1.37, 107)
_CASES = [
    (
        "base",
        [9.443333333333333, 0.15333333333333243, 1.3066666666666666],
        [1.3465934239533706, 0.7803124322178334, 0.9820157202411488],
        _COEFF,
    ),
    (
        "r12",
        [9.376666666666667, 0.18666666666666742, 1.3733333333333333],
        [1.2797675382541907, 0.8147293703152592, 1.0498456011881645],
        _COEFF,
    ),
    (
        "r32",
        [9.443333333333333, 0.15333333333333243, 1.3066666666666666],
        [1.3204245373461099, 0.9027799092469362, 1.1175676405738817],
        _COEFF,
    ),
    (
        "r13",
        [9.443333333333333, 0.15333333333333243, 1.3066666666666666],
        [1.489130000799503, 0.6798738024523949, 0.8103088020526443],
        _COEFF,
    ),
    (
        "term0",
        [9.443333333333333, 0.15333333333333243, 1.3066666666666666],
        [1.3465934239533706, 0.7803124322178334, 0.9820157202411488],
        (3.25, 0, 0, 1.05, 1.37, 107),
    ),
    (
        "term1",
        [9.443333333333333, 0.15333333333333243, 1.3066666666666666],
        [1.3465934239533706, 0.7803124322178334, 0.9820157202411488],
        (0, -1.75, 0, 1.05, 1.37, 107),
    ),
    (
        "term2",
        [9.443333333333333, 0.15333333333333243, 1.3066666666666666],
        [1.3465934239533706, 0.7803124322178334, 0.9820157202411488],
        (0, 0, 2.625, 1.05, 1.37, 107),
    ),
    (
        "reversed",
        [1.3465934239533706, 0.7803124322178334, 0.9820157202411488],
        [9.443333333333333, 0.15333333333333243, 1.3066666666666666],
        (3.25, 2.625, -1.75, 1.37, 1.05, 107),
    ),
    ("planar", [9.25, 9.75, 0.5], [0.25, 1.25, 0.5], _COEFF),
    ("straight", [9.25, 9.75, 0.5], [1.5, 9.75, 0.5], _COEFF),
    ("floor", [9.25, 9.75, 0.5], [1.5, 9.7505, 0.5], _COEFF),
    ("equilibrium", [9.25, 9.75, 0.5], [0.25, 1.25, 0.5], (3.25, -1.75, 2.625, 1, 1.5, 90)),
]


def _chain(xyz):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, column in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    types = np.arange(len(xyz) - 2, dtype=np.uint64)
    for offset, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, types + offset)
    angles.insert("type_id", types)
    frame["angles"] = angles
    return frame


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
@pytest.mark.parametrize("row", range(len(_CASES)), ids=[case[0] for case in _CASES])
def test_periodic_triangle(row, driver):
    _, left, right, coeff = _CASES[row]
    frame = _chain([left, [0.25, 9.75, 0.5], right])
    run = driver(device="cpu", units="lj")
    run.set_evaluator(atv.potentials.angle.Cross(*([v] for v in coeff[:5]), [np.deg2rad(coeff[5])]))
    if driver is atv.md.MD:
        run.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        run.run(frame, 0)
    else:
        run.run(frame)
    expected = _PINS[row]
    for field in ("energy", "energy_angle"):
        assert frame.meta[field] == pytest.approx(expected[0], rel=1e-8, abs=0)
    forces = np.column_stack([np.asarray(frame["atoms"][key]) for key in ("fx", "fy", "fz")])
    # Planar, straight and equilibrium zeros are structural.
    np.testing.assert_allclose(np.r_[forces.ravel(), frame.meta["stress"]], expected[1:], rtol=1e-8, atol=0)


def test_constructor_exposes_read_only_tables():
    tables = {"Kss": [3.25], "Kbs0": [-1.75], "Kbs1": [2.625], "r00": [1.05], "r01": [1.37], "theta0": [1.87]}
    term = atv.potentials.angle.Cross(**tables)
    for name, values in tables.items():
        assert getattr(term, name) == values
        with pytest.raises(AttributeError):
            setattr(term, name, [0.0])


def test_mixed_chain_with_pair_energy():
    # Same version, units and box. Angles 1-2-3 and 2-3-4 use the two columns
    # below. pair_style lj/cut 2.5, pair_coeff * * 1 1, special_bonds lj 1 1 1.
    # Output pe, eangle, gather_atoms f, volume * compute pressure NULL pair angle.
    frame = _chain([[9.25, 9.75, 0.5], [0.25, 9.75, 0.5], [0.25, 1.25, 0.5], [1.35, 1.85, 1.3]])
    run = atv.Evaluate(device="cpu", units="lj")
    run.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    run.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5, energy_shift=False))
    run.set_evaluator(
        atv.potentials.angle.Cross(
            [3.25, -1.4], [-1.75, 0.75], [2.625, -0.9], [1.05, 1.21], [1.37, 1.13], np.deg2rad([107, 95]).tolist()
        )
    )
    run.run(frame)
    assert frame.meta["energy"] == pytest.approx(-1.096782832458789, rel=1e-8, abs=0)
    assert frame.meta["energy_angle"] == pytest.approx(-0.3270696370371487, rel=1e-8, abs=0)
    forces = np.column_stack([np.asarray(frame["atoms"][key]) for key in ("fx", "fy", "fz")])
    np.testing.assert_allclose(
        forces.ravel(),
        [
            -22.855679106349072,
            0.7326281617739268,
            0,
            23.288324104585243,
            -0.46518469247069044,
            -0.040562746385293405,
            -0.027252133032159453,
            -0.12237523775529036,
            0.33539392107912125,
            -0.4053928652040133,
            -0.14506823154794585,
            -0.29483117469382786,
        ],
        rtol=1e-8,
        atol=0,
    )
    np.testing.assert_allclose(
        frame.meta["stress"],
        [
            22.409746954624644,
            -0.48820614288362174,
            -0.2358649397550623,
            -0.8922032164766673,
            -0.32431429216321067,
            -0.11605458523835671,
        ],
        rtol=1e-8,
        atol=0,
    )
