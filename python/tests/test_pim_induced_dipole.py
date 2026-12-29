"""Self-consistent polarization through the public Evaluate and MD drivers."""

import gc

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

# Applequist, Carl & Fung (1972), Thole (1981). Python 3.12.3, git b8e7e3a61,
# tools/metalwalls_oracle/inputs/metalwalls/pim-induced-dipole-bulk/closed_form_check.py.
# For charges +1,-1 at R=3 Å, solve the two longitudinal equations exactly and
# differentiate -k chi E²/2. Columns m0, m1, U, F0x in e·Å, eV and eV/Å.
# Both moments and F0 are parallel to delta. The pair virial is -delta ⊗ F0.
_AXIAL = (3, 0, 0)
_TILTED = (1, -2, 2)
_ALPHA = (1, 1.5)
_CASES = [
    pytest.param(
        _AXIAL,
        _ALPHA,
        None,
        None,
        0.12448132780082986,
        0.18049792531120326,
        -0.24397739572818325,
        0.3492691337609886,
        id="bare",
    ),
    pytest.param(
        _AXIAL,
        _ALPHA,
        0.39,
        None,
        0.08288254521570944,
        0.12342697961661496,
        -0.12040946814818056,
        0.040341074209072465,
        id="thole",
    ),
    pytest.param(
        _TILTED,
        _ALPHA,
        0.39,
        None,
        0.08288254521570944,
        0.12342697961661496,
        -0.12040946814818056,
        0.013447024736357489,
        id="rotated",
    ),
    pytest.param(
        _TILTED,
        _ALPHA,
        None,
        1.5,
        0.07403453896248656,
        0.11057775231651516,
        -0.0971338090119826,
        0.017842666060144712,
        id="tt",
    ),
    pytest.param(
        _TILTED,
        _ALPHA,
        0.39,
        1.5,
        0.05288839991580743,
        0.07954709055347511,
        -0.05083657179576067,
        -0.007196185555899458,
        id="combined",
    ),
    pytest.param(
        _TILTED, (1, 0), 0.39, 1.5, 0.07307822712948989, 0, -0.03845012977062563, 0.007225506271898152, id="mixed"
    ),
    pytest.param(_TILTED, (0, 0), 0.39, None, 0, 0, 0, 0, id="inactive"),
]


def _dimer(delta=_AXIAL, missing=None, charge=1.0):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(50)
    atoms = molpy.Block()
    for axis, offset in zip("xyz", delta, strict=True):
        atoms.insert(axis, np.array([10.0, 10.0 + offset]))
        atoms.insert("v" + axis, np.zeros(2))
    atoms.insert("mass", np.full(2, 12.0))
    atoms.insert("tag", np.array([17, 3], dtype=np.int32))
    if missing != "type_id":
        atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
    if missing != "charge":
        atoms.insert("charge", np.array([charge, -charge]))
    frame["atoms"] = atoms
    return frame


@pytest.fixture(
    params=[pytest.param("evaluate", marks=needs_neighbor), pytest.param("md", marks=needs("ATV_BUILD_MD"))]
)
def driver(request):
    if request.param == "md":
        return atv.md.MD(units="metal").set_integrator(atv.md.integrator.VelocityVerlet(0.001)), (0,)
    return atv.Evaluate(units="metal"), ()


def _check(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()
    zero = expected == 0
    np.testing.assert_allclose(actual[zero], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual[~zero], expected[~zero], rtol=1e-8, atol=0)


@pytest.mark.parametrize("delta,alpha,a,b,m0,m1,energy,fx", _CASES)
def test_run_matches_longitudinal_solution(driver, delta, alpha, a, b, m0, m1, energy, fx):
    sim, steps = driver
    frame = _dimer(delta)
    pim = atv.potentials.pair.PimInducedDipole(20, alpha)
    pim.set_damping(a, b)
    pim.set_convergence(1e-14)
    pim.set_max_iter(500)
    sim.set_neighbor(atv.neighbor.NeighborList(20, 0.5)).set_evaluator(pim).run(frame, *steps)
    assert pim.last_pol_converged
    assert (0 < pim.last_pol_iters <= 500) if any(alpha) else pim.last_pol_iters == 0
    _check([pim.last_pol_energy, frame.meta["energy"]], [energy, energy])
    np.testing.assert_array_equal(np.sort(pim.dipole_tags), [3, 17])
    _check(pim.last_mu[np.argsort(pim.dipole_tags)], np.outer([m1, m0], delta) / 3)
    force = np.asarray(delta) * (fx / delta[0])
    atoms = frame["atoms"]
    np.testing.assert_array_equal(atoms["tag"], [17, 3])
    _check(np.column_stack([atoms["induced_dipole_" + axis] for axis in "xyz"]), np.outer([m0, m1], delta) / 3)
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    _check(forces[np.argsort(atoms["tag"])], [-force, force])
    virial = -np.outer(delta, force)
    _check(frame.meta["stress"], virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])


def test_pim_exported_only_from_pair():
    assert "PimInducedDipole" in atv.potentials.pair.__all__
    assert atv.potentials.pair.PimInducedDipole is _cpp.PimInducedDipole
    assert "PimInducedDipole" not in atv.potentials.__all__
    assert not hasattr(atv.potentials, "PimInducedDipole")


def test_parameters_and_results_are_read_only():
    pim = atv.potentials.pair.PimInducedDipole(cutoff=20, alpha_by_type=_ALPHA)
    assert pim.device == "cpu"
    assert pim.cutoff == 20 and pim.alpha_by_type == list(_ALPHA)
    assert pim.thole_a == 0.39 and pim.tt_b is None
    assert pim.tol == 1e-10 and pim.max_iter == 100
    assert not pim.last_pol_converged
    assert pim.last_mu.shape == (0, 3) and pim.dipole_tags.shape == (0,)
    for name in (
        "device",
        "cutoff",
        "alpha_by_type",
        "thole_a",
        "tt_b",
        "tol",
        "max_iter",
        "last_mu",
        "dipole_tags",
        "last_pol_iters",
        "last_pol_converged",
        "last_pol_energy",
    ):
        with pytest.raises(AttributeError):
            setattr(pim, name, getattr(pim, name))
    pim.set_damping(None, tt_b=1.5)
    pim.set_convergence(1e-14)
    pim.set_max_iter(500)
    assert pim.thole_a is None and pim.tt_b == 1.5
    assert pim.tol == 1e-14 and pim.max_iter == 500


@pytest.mark.parametrize("a,b", [(0, None), (None, -1), (np.nan, 1), (1, np.inf)])
def test_set_damping_rejects_invalid_values(a, b):
    pim = atv.potentials.pair.PimInducedDipole(20, _ALPHA)
    with pytest.raises(ValueError, match="finite"):
        pim.set_damping(a, b)
    assert pim.thole_a == 0.39 and pim.tt_b is None


def test_set_evaluator_keeps_temporary_alive(driver):
    sim, steps = driver
    sim.set_neighbor(atv.neighbor.NeighborList(20, 0.5))
    sim.set_evaluator(atv.potentials.pair.PimInducedDipole(20, _ALPHA))
    gc.collect()
    frame = _dimer()
    sim.run(frame, *steps)
    _check(frame.meta["energy"], -0.12040946814818056)


def test_run_refreshes_solution_and_preserves_snapshots(driver):
    sim, steps = driver
    pim = atv.potentials.pair.PimInducedDipole(20, _ALPHA)
    sim.set_neighbor(atv.neighbor.NeighborList(20, 0.5)).set_evaluator(pim)
    sim.run(_dimer(), *steps)
    tags, moments = pim.dipole_tags, pim.last_mu
    saved = moments.copy()
    tags[0] = 99
    assert pim.dipole_tags[0] != 99
    sim.run(_dimer(charge=0.0), *steps)
    _check(pim.last_mu, np.zeros((2, 3)))
    assert pim.last_pol_energy == 0
    np.testing.assert_array_equal(moments, saved)


@needs_neighbor
def test_evaluate_converts_dipoles_between_run_and_frame_units():
    frame = _dimer()
    pim = atv.potentials.pair.PimInducedDipole(2, [0.001, 0])
    sim = atv.Evaluate(units="nano")
    sim.set_neighbor(atv.neighbor.NeighborList(2, 0.05)).set_evaluator(pim).run(frame)
    # One active site, alpha / r² in e·nm on the evaluator and e·Å on the input frame.
    _check(pim.last_mu[pim.dipole_tags == 17], [[0.001 / 0.3**2, 0, 0]])
    assert frame.meta["units_style"] == "metal"
    _check(frame["atoms"]["induced_dipole_x"], [1 / 9, 0])
    _check(atv.units.convert(frame, "nano")["atoms"]["induced_dipole_x"], [1 / 90, 0])


@needs("ATV_BUILD_MD")
def test_set_damping_refreshes_first_verlet_kick():
    continued, fresh = _dimer(), _dimer()
    for frame in (continued, fresh):
        pim = atv.potentials.pair.PimInducedDipole(20, _ALPHA)
        md = atv.md.MD(units="metal").set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        md.set_neighbor(atv.neighbor.NeighborList(20, 0.5)).set_evaluator(pim)
        if frame is continued:
            md.run(frame, 0)
        pim.set_damping(None)
        md.run(frame, 1)
    for field in ("x", "vx", "fx", "induced_dipole_x"):
        _check(continued["atoms"][field], fresh["atoms"][field])


@needs("ATV_BUILD_MD")
def test_md_step_updates_induced_dipoles():
    md = atv.md.MD(units="metal").set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    pim = atv.potentials.pair.PimInducedDipole(20, [1, 0])
    md.set_neighbor(atv.neighbor.NeighborList(20, 0.5)).set_evaluator(pim)
    # Reverse the spatial order across a bin boundary to exercise molpy row restoration.
    frame = _dimer((-3, 0, 0))
    frame["atoms"]["x"][:] += 2.75
    md.run(frame, 1)
    np.testing.assert_array_equal(pim.dipole_tags, [3, 17])
    np.testing.assert_array_equal(frame["atoms"]["tag"], [17, 3])
    distance = np.ptp(frame["atoms"]["x"])
    assert 0 < distance < 3
    # One active site has mu = alpha / r² at the final separation.
    _check(pim.last_mu[pim.dipole_tags == 17], [[-1 / distance**2, 0, 0]])
    _check(frame["atoms"]["induced_dipole_x"], [-1 / distance**2, 0])


@pytest.mark.parametrize("missing", ["charge", "type_id"])
def test_run_requires_atom_inputs(driver, missing):
    sim, steps = driver
    sim.set_neighbor(atv.neighbor.NeighborList(20, 0.5)).set_evaluator(atv.potentials.pair.PimInducedDipole(20, _ALPHA))
    with pytest.raises((RuntimeError, ValueError, IndexError), match=missing):
        sim.run(_dimer(missing=missing), *steps)


@pytest.mark.parametrize("cutoff", [None, 18])
def test_run_requires_covering_list(driver, cutoff):
    sim, steps = driver
    if cutoff is not None:
        sim.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.5))
    sim.set_evaluator(atv.potentials.pair.PimInducedDipole(20, _ALPHA))
    with pytest.raises((RuntimeError, ValueError), match=r"(?i)neighbor|cutoff"):
        sim.run(_dimer(), *steps)


def test_run_reports_unconverged_dipoles(driver):
    sim, steps = driver
    pim = atv.potentials.pair.PimInducedDipole(20, _ALPHA)
    pim.set_damping(None)
    pim.set_max_iter(1)
    sim.set_neighbor(atv.neighbor.NeighborList(20, 0.5)).set_evaluator(pim)
    with pytest.raises(RuntimeError, match="did not converge"):
        sim.run(_dimer(), *steps)
    assert not pim.last_pol_converged and pim.last_pol_iters == 1
    assert pim.last_mu.shape == (0, 3) and pim.dipole_tags.shape == (0,)
