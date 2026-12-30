"""Periodic MOF-FF bends and explicit endpoint terms on a local Frame."""

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4, units lj, full, p p p, charges zero.
# buck6d/coul/gauss/dsf smooth 3.2, widths .608, coefficients below.
# cosine/buck6d K 3 37, zero bonds 1-2-3, special_bonds lj 0 0 1 coul 0 0 1.
# run 0, norm no. pe, eangle, epair, gathered f, volume * pressure NULL angle pair.
_PINS = {
    "both": (
        4.164595265965403,
        4.901345052417739,
        -0.7367497864523355,
        [
            -0.0045043909371276225,
            -3.394709040161823,
            -0.30118014659121783,
            0.5950127259149114,
            6.62890143317565,
            0.2206399120989202,
            -0.5905083349777838,
            -3.234192393013827,
            0.08054023449229764,
        ],
        [
            -0.7330679789179615,
            -2.9101766674610965,
            -0.2862902858126366,
            -0.22369282108523295,
            0.43950295803049233,
            -0.1203874853609973,
        ],
    ),
    "bend": (
        4.901345052417739,
        4.901345052417739,
        0,
        [
            -1.1849180464571618,
            -3.3325820056607687,
            0.4443442674214353,
            0.5950127259149114,
            6.62890143317565,
            0.2206399120989202,
            0.5899053205422504,
            -3.2963194275148813,
            -0.6649841795203555,
        ],
        [
            2.0704144529421202,
            -2.9024107881484653,
            0.8319963352063432,
            -0.3712445280252372,
            -1.331117525249559,
            -0.027196933609415663,
        ],
    ),
    "endpoint": (
        -0.7367497864523355,
        0,
        -0.7367497864523355,
        [
            1.1804136555200342,
            -0.06212703450105443,
            -0.7455244140126531,
            0,
            0,
            0,
            -1.1804136555200342,
            0.06212703450105443,
            0.7455244140126531,
        ],
        [
            -2.8034824318600813,
            -0.007765879312631804,
            -1.1182866210189797,
            0.14755170694000427,
            1.7706204832800514,
            -0.09319055175158164,
        ],
    ),
    "switch": (
        -0.34800154659334204,
        0,
        -0.34800154659334204,
        [
            0.039758392757685175,
            -0.002092546987246588,
            -0.025110563846959057,
            0,
            0,
            0,
            -0.039758392757685175,
            0.002092546987246588,
            0.025110563846959057,
        ],
        [
            -0.0944261827995023,
            -0.0002615683734058235,
            -0.03766584577043859,
            0.004969799094710647,
            0.05963758913652776,
            -0.003138820480869882,
        ],
    ),
    "shift": (
        4.532986267112197,
        4.901345052417739,
        -0.3683587853055416,
        [
            -0.0045043909371276225,
            -3.394709040161823,
            -0.30118014659121783,
            0.5950127259149114,
            6.62890143317565,
            0.2206399120989202,
            -0.5905083349777838,
            -3.234192393013827,
            0.08054023449229764,
        ],
        [
            -0.7330679789179615,
            -2.9101766674610965,
            -0.2862902858126366,
            -0.22369282108523295,
            0.43950295803049233,
            -0.1203874853609973,
        ],
    ),
}

_XYZ = np.array([[9.125, 0.25, 1.25], [0.25, 9.75, 0.5], [1.5, 0.125, 9.75]])


def _frame(xyz=_XYZ):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.array([0, 0, 1], dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, index in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
        angles.insert(key, np.array([index], dtype=np.uint64))
    frame["angles"] = angles
    return frame


def _term(case):
    diagonal = (71, 2.1, 5, 2, 3.2)
    mixed = (0, 3.061, 0, 4.521, 3.2) if case == "bend" else (1030, 3.061, 457.179, 4.521, 3.2)
    return atv.potentials.angle.CosineBuck6D(
        [0 if case in ("endpoint", "switch") else 2.75],
        [3],
        [np.deg2rad(37)],
        {(0, 0): diagonal, (1, 1): diagonal, (1, 0): mixed},
        smooth=0.75 if case == "switch" else 1,
        energy_shift=case == "shift",
    )


def _results(frame):
    forces = np.column_stack([np.asarray(frame["atoms"][key]) for key in ("fx", "fy", "fz")])
    return np.r_[
        frame.meta["energy"],
        frame.meta["energy_angle"],
        frame.meta["energy_pair"],
        forces.ravel(),
        frame.meta["stress"],
    ]


@pytest.mark.parametrize("case", _PINS)
@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
def test_run_periodic_angle(driver, case):
    frame = _frame()
    run = driver(device="cpu", units="lj")
    run.set_neighbor(atv.neighbor.NeighborList(3.2, 0.3))
    run.set_evaluator(_term(case))
    if driver is atv.md.MD:
        run.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        run.run(frame, 0)
    else:
        run.run(frame)
    energy, angle, pair, forces, stress = _PINS[case]
    np.testing.assert_allclose(_results(frame), np.r_[energy, angle, pair, forces, stress], rtol=1e-8, atol=0)
