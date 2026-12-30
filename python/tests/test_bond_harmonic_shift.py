"""Shifted harmonic bonds in Evaluate and MD."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest


def test_read_only_parameters():
    values = {"Umin": [2, -1], "r0": [1, 1.5], "rc": [1.5, 1]}
    term = atv.potentials.bond.HarmonicShift(**values)
    assert term.truncate is False
    for key, expected in values.items():
        copy = getattr(term, key)
        assert copy == expected
        copy[0] = 42
        assert getattr(term, key) == expected
        with pytest.raises(AttributeError):
            setattr(term, key, copy)
    with pytest.raises(AttributeError):
        term.truncate = True


def _frame(xyz, types):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    atoms = molpy.Block()
    for key, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(len(xyz)))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    bonds.insert("atomi", np.arange(len(types), dtype=np.uint32))
    bonds.insert("atomj", np.arange(1, len(types) + 1, dtype=np.uint32))
    bonds.insert("type_id", np.array(types, dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def _check(frame, energy, forces, stress):
    for key in ("energy", "energy_bond"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    actual = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    np.testing.assert_allclose(actual.ravel(), forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], stress, rtol=1e-8, atol=0)


# LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 3, harmonic/shift and
# harmonic/shift/cut. Input coordinates and coefficients below, types 1,2 map to 0,1.
# run 0, thermo_modify norm no, pe = ebond, gather_atoms f by ID, pressure NULL bond times volume.
@pytest.mark.parametrize(
    "truncate, energy, forces, stress",
    [
        (
            False,
            -3.3184599837765085,
            [
                0.29154047355801416,
                -0.19436031570534276,
                0.14577023677900708,
                -3.1435533575587997,
                -0.9464448378949716,
                2.1358400704216214,
                -7.73000132944831,
                3.5828084336270285,
                -3.909612493885105,
                10.582014213449096,
                -2.4420032800267144,
                1.6280021866844763,
            ],
            [
                -18.75962579418676,
                -1.103772360557425,
                -1.4931418614793057,
                3.1094818722642072,
                -1.1101694337776258,
                1.1080182784173322,
            ],
        ),
        (
            True,
            -5.086984857312426,
            [
                0.29154047355801416,
                -0.19436031570534276,
                0.14577023677900708,
                -3.1435533575587997,
                -0.9464448378949716,
                2.1358400704216214,
                2.8520128840007857,
                1.1408051536003143,
                -2.2816103072006286,
                0,
                0,
                0,
            ],
            [
                -1.5638526973319804,
                -0.1880211305474072,
                -1.0861413148081867,
                -0.8587734577792034,
                1.5353341195846482,
                0.49751745841065365,
            ],
        ),
    ],
)
def test_run_periodic_bonds(truncate, energy, forces, stress):
    frame = _frame([(0.25, 1.125, 2.25), (11.5, 1.625, 1.875), (10.875, 1.375, 2.375), (9.25, 1.75, 2.125)], [0, 1, 0])
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.HarmonicShift([2, 3.5], [1, 0.625], [1.5, 1.25], truncate=truncate))
    driver.run(frame)
    _check(frame, energy, forces, stress)


# Same deck with one dimer. Rows give r, ebond, fx on atom 2 and xx virial.
@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize(
    "depth, rest, crossing, samples",
    [
        (
            2,
            1,
            1.5,
            [
                (0, 6, 0, 0),
                (0.5, 0, 8, 4),
                (1, -2, 0, 0),
                (1.5 - 2**-20, -7.629387255292386e-6, -7.9999847412109375, -11.999969482436427),
                (1.5, 0, -8, -12),
                (1.5 + 2**-20, 7.629401807207614e-6, -8.000015258789062, -12.000030517592677),
                (1.875, 4.125, -14, -26.25),
                (1.125, -1.875, -2, -2.25),
            ],
        ),
        (1.5, 0, 1.25, [(0, -1.5, 0, 0), (1.25, 0, -2.4, -3), (1.875, 1.875, -3.6, -6.75)]),
        (-1, 1.5, 1, [(0.5, -3, -8, -4), (1, 0, -4, -4), (1.5, 1, 0, 0)]),
    ],
)
def test_run_dimer(truncate, depth, rest, crossing, samples):
    frame = _frame([(3, 4, 5), (3, 4, 5)], [0])
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.HarmonicShift([depth], [rest], [crossing], truncate))
    for r, energy, force, virial in samples:
        frame["atoms"].insert("x", np.array([3.0, 3.0 + r]))
        driver.run(frame)
        if truncate and r > crossing:
            _check(frame, 0, [0] * 6, [0] * 6)
            continue
        _check(frame, energy, [-force, 0, 0, force, 0, 0], [virial, 0, 0, 0, 0, 0])


def test_md_retains_temporary_evaluator(bonded_frame):
    driver = atv.md.MD(device="cpu", units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
    driver.set_evaluator(atv.potentials.bond.HarmonicShift([2], [1], [1.5], truncate=True))
    gc.collect()
    driver.run(bonded_frame, 0)
    # At r = r0, the potential is -Umin.
    assert bonded_frame.meta["energy_bond"] == -2
