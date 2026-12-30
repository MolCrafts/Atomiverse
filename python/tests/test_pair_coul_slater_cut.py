"""Slater electrostatics on charged periodic Frames."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")


def test_slater_read_only_parameters():
    default = atv.potentials.pair.CoulSlaterCut(1.2, 9)
    assert default.special_bonds == (1, 1, 1)
    assert default.coulomb is None
    pair = atv.potentials.pair.CoulSlaterCut(1.2, 9, s12=0, s13=0.25, s14=0.5, coulomb=2)
    assert pair.special_bonds == (0, 0.25, 0.5)
    assert pair.coulomb == 2
    with pytest.raises(AttributeError):
        pair.special_bonds = (1, 1, 1)
    with pytest.raises(AttributeError):
        pair.coulomb = 1


def _frame(xyz, charged=True):
    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.ortho([24, 25, 26])
    atoms = molpy.Block()
    n = len(xyz)
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.arange(n, dtype=np.uint64) % 2)
    for axis, values in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, values.copy())
    if charged:
        atoms.insert("charge", np.resize([0.8, -0.65, 0.37, -0.94, 0.42], n))
    frame["atoms"] = atoms
    return frame


# LAMMPS 22 Jul 2025 Update 4, units real, periodic cell and charges above.
# pair_style coul/slater/cut <decay> 9, pair_coeff * *, dielectric <eps>,
# zero velocities, run 0. pe = epair = ecoul, gather f by id and convert
# pxx ... pyz to the virial by multiplying by volume / 68568.415.
@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
@pytest.mark.parametrize(
    "xyz,decay,eps,energy,forces,virial",
    [
        pytest.param(
            [[0.18, 3.2, 4.13], [23.87, 3.41, 4.02], [2.8, 1.77, 6.36], [22.32, 6.18, 3.53], [7.8, 5.1, 3.64]],
            1.2,
            1,
            -142.9265149885937,
            [
                [-41.62448114745848, 34.835516656864115, -16.068523881255242],
                [38.772200137311984, -34.18189779374905, 14.348566969544974],
                [-1.0603014796207733, 0.22770524977775297, 0.8706276973965412],
                [2.6132427548985664, -1.6284088312557898, 1.3859613773601338],
                [1.2993397348687057, 0.7470847183629712, -0.5366321630464074],
            ],
            [
                -9.757034663584994,
                -10.937014396122064,
                -0.20546966797900446,
                19.914602050541532,
                -8.834036437683455,
                4.878765251072418,
            ],
            id="periodic",
        ),
        pytest.param(
            [[0.12, 4.1, 6.2], [23.96, 4.23, 6.13]],
            1.2,
            2.75,
            -51.36430778452682,
            [
                [-5.919841777793978, 4.809871444457631, -2.5899307777848732],
                [5.919841777793978, -4.809871444457631, 2.5899307777848732],
            ],
            [
                -0.9471746844470488,
                -0.6252832877794959,
                -0.18129515444494082,
                0.7695794311132148,
                -0.41438892444557496,
                0.3366910011120349,
            ],
            id="overlap",
        ),
        pytest.param(
            [[1, 2, 3], [7, 5, 7]],
            0.35,
            1,
            -22.10852871101784,
            [
                [2.174609381411591, 1.0873046907057955, 1.4497395876077273],
                [-2.174609381411591, -1.0873046907057955, -1.4497395876077273],
            ],
            [
                -13.047656288469549,
                -3.2619140721173867,
                -5.798958350430909,
                -6.523828144234774,
                -8.698437525646364,
                -4.349218762823181,
            ],
            id="far",
        ),
        pytest.param(
            [(1.0 + i * 0.41, 3.0 + i % 3, 4.0 + i % 4) for i in range(13)],
            1.2,
            2.75,
            -163.9460276538306,
            [
                [-2.791690670045005, 0.40042677223088474, 12.09942114872164],
                [5.221075569757463, 3.9735974028826404, -16.15006457720337],
                [-4.936543684448864, -5.820100012256399, 5.43486148007729],
                [2.0955205398253582, 9.363236364320418, -4.58490547653874],
                [1.3143097308073843, -0.2233672404066428, 0.35963017043000756],
                [6.169757453862257, 2.1483891759251232, -1.1742817106232581],
                [19.17661304505009, 11.06656700466588, -15.918923573747335],
                [-6.6898334403720545, -5.061470755426206, 5.906642805683717],
                [-12.013980701278115, -13.368800288087193, 12.953245928688103],
                [-6.477491046362767, -3.3697480602506977, 2.008463104664478],
                [1.9699530847656, 9.497106526839413, 12.92040750826725],
                [-5.461434061915615, -9.534234225678313, -10.46114379837966],
                [2.4237441803542654, 0.928397335241093, -3.3933530100401192],
            ],
            [
                -24.488954983393445,
                -44.963624766304335,
                -37.861411761671754,
                -30.66889704260226,
                7.166145980603673,
                16.54197970670256,
            ],
            id="mixed",
        ),
    ],
)
def test_slater_periodic_outputs(driver, xyz, decay, eps, energy, forces, virial):
    frame = _frame(xyz)
    sim = driver(units="real")
    sim.set_neighbor(atv.neighbor.NeighborList(9, 0.5))
    sim.set_evaluator(atv.potentials.pair.CoulSlaterCut(decay_length=decay, cutoff=9, coulomb=332.06371 / eps))
    if driver is atv.md.MD:
        sim.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        sim.set_barostat(atv.md.barostat.BerendsenBarostat(0.0, 0.5, 1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    for key in ("energy", "energy_pair"):
        np.testing.assert_allclose(frame.meta[key], energy, rtol=1e-8, atol=0)
    atoms = frame["atoms"]
    rows = np.argsort(atoms["tag"])
    actual = np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(actual[rows], forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


@pytest.mark.parametrize("r", [9.0, 9.25])
def test_slater_excludes_cutoff_and_skin(r):
    frame = _frame([(1, 2, 3), (1 + r, 2, 3)])
    sim = atv.Evaluate(units="real")
    sim.set_neighbor(atv.neighbor.NeighborList(9, 0.5))
    sim.set_evaluator(atv.potentials.pair.CoulSlaterCut(1.2, 9))
    sim.run(frame)
    assert frame.meta["energy"] == frame.meta["energy_pair"] == 0
    for key in ("fx", "fy", "fz"):
        np.testing.assert_array_equal(frame["atoms"][key], [0, 0])
    np.testing.assert_array_equal(frame.meta["stress"], np.zeros(6))


def test_slater_bare_limit():
    # At this length the screening exponential rounds to zero.
    frame = _frame([(1, 2, 3), (5, 2, 3)])
    sim = atv.Evaluate(units="real")
    sim.set_neighbor(atv.neighbor.NeighborList(9, 0.5))
    pair = atv.potentials.pair.CoulSlaterCut(1e-200, 9, coulomb=1)
    assert pair.decay_length == 1e-200 and pair.cutoff == 9
    sim.set_evaluator(pair)
    sim.run(frame)
    energy = -0.8 * 0.65 / 4
    assert frame.meta["energy"] == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(frame["atoms"]["fx"], [-energy / 4, energy / 4], rtol=1e-12, atol=0)


@pytest.mark.parametrize("cutoff", [None, 8.9])
def test_slater_requires_covering_list(cutoff):
    sim = atv.Evaluate(units="real")
    if cutoff is not None:
        sim.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.5))
    sim.set_evaluator(atv.potentials.pair.CoulSlaterCut(1.2, 9))
    with pytest.raises(RuntimeError, match=r"(?i)neighbor|cutoff"):
        sim.run(_frame([(1, 2, 3), (2, 2, 3)]))


def test_slater_requires_charge():
    sim = atv.Evaluate(units="real")
    sim.set_neighbor(atv.neighbor.NeighborList(9, 0.5))
    sim.set_evaluator(atv.potentials.pair.CoulSlaterCut(1.2, 9))
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(_frame([(1, 2, 3), (2, 2, 3)], charged=False))


@pytest.mark.parametrize("weight", [0.0, 0.25])
def test_slater_scales_full_bonded_interaction(bonded_frame, weight):
    # Unit bond and lambda=2 give t=1. No other site carries charge.
    bonded_frame["atoms"].insert("charge", np.array([1.0, -1.0, 0.0, 0.0]))
    sim = atv.Evaluate(units="lj").set_neighbor(atv.neighbor.NeighborList(4, 0.5))
    sim.set_evaluator(atv.potentials.pair.CoulSlaterCut(2, 4, s12=weight)).run(bonded_frame)
    assert bonded_frame.meta["energy"] == pytest.approx(-weight * (1 - 1.5 / np.e), rel=1e-12, abs=0)
    assert bonded_frame["atoms"]["fx"][0] == pytest.approx(weight * (1 - 2.5 / np.e), rel=1e-12, abs=0)
