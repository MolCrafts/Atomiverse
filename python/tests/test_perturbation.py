"""Fixed-coordinate paired energy and derivative snapshots."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp
from atomiverse.neighbor import NeighborList
from atomiverse.perturbation import SoftCorePerturbation
from atomiverse.potentials.pair import CoulSoft, LJSoft


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"])
def device(request):
    return request.param


@pytest.fixture
def n_atoms():
    return 27


def test_run_preserves_geometry_and_orders_snapshots(device, argon_frame, n_atoms):
    frame = argon_frame
    atoms = frame["atoms"]
    atoms.insert("tag", np.arange(n_atoms, dtype=np.int32)[::-1].copy())
    atoms["x"][0] += 0.1  # Break lattice symmetry for the force check.
    before = np.column_stack([atoms[key] for key in "xyz"])[np.argsort(atoms["tag"])]
    pair = LJSoft(1, 3, 4)
    window = SoftCorePerturbation(pair, NeighborList(4, 0.3), units="lj", device=device)
    ab = window.run(frame, 0, 0.6)
    assert ab.energy_a == 0
    assert ab.delta_energy == ab.energy_b == float(frame.meta["energy"]) < 0
    force_b = frame["atoms"]["fx"].copy()
    stress_b = np.array(frame.meta["stress"])
    assert np.any(force_b)
    assert pair.lambda_ == 0.6
    assert pair.dU_dlambda() == ab.derivative_b
    with pytest.raises(AttributeError):
        ab.energy_b = 0
    bc = window.run(frame, 0.6, 1)
    assert (bc.energy_a, bc.derivative_a) == (ab.energy_b, ab.derivative_b)
    ba = window.run(frame, 0.6, 0)
    assert ba == (ab.energy_b, 0, -ab.delta_energy, ab.derivative_b, ab.derivative_a)
    atoms = frame["atoms"]
    after = np.column_stack([atoms[key] for key in "xyz"])[np.argsort(atoms["tag"])]
    np.testing.assert_array_equal(after, before)
    np.testing.assert_array_equal(atoms["fx"], 0)
    bb = window.run(frame, 0.6, 0.6)
    np.testing.assert_array_equal(frame["atoms"]["fx"], force_b)
    np.testing.assert_array_equal(frame.meta["stress"], stress_b)
    assert bb.delta_energy == 0
    assert bb.derivative_a == bb.derivative_b == ab.derivative_b


def test_run_rejects_invalid_windows_before_evaluation(device, argon_frame):
    pair = LJSoft(1, 3, 4, p=0.5, lambda_=0.3)
    window = SoftCorePerturbation(pair, NeighborList(4, 0.3), units="lj", device=device)
    for a, b in [(0, 1), (-0.1, 0.4), (0.2, np.nan), (np.inf, 0.5)]:
        with pytest.raises(ValueError, match="lambda"):
            window.run(argon_frame, a, b)
        assert pair.lambda_ == 0.3
        assert "energy" not in argon_frame.meta
    assert window.run(argon_frame, 0, 0.5).delta_energy < 0


def test_run_recovers_after_missing_charges(device, argon_frame, n_atoms):
    window = SoftCorePerturbation(CoulSoft(4, 3), NeighborList(4, 0.3), units="lj", device=device)
    with pytest.raises(RuntimeError, match="charge"):
        window.run(argon_frame, 0, 1)
    argon_frame["atoms"].insert("charge", np.ones(n_atoms))
    assert window.run(argon_frame, 0, 1).delta_energy > 0


def test_constructor_requires_exclusive_soft_term():
    neighbor = NeighborList(4, 0.3)
    with pytest.raises(TypeError, match="LJSoft"):
        SoftCorePerturbation(object(), neighbor)
    pair = LJSoft(1, 3, 4)
    window = SoftCorePerturbation(pair, neighbor)
    with pytest.raises(RuntimeError, match="attached"):
        SoftCorePerturbation(pair, NeighborList(4, 0.3))
    del window
    SoftCorePerturbation(pair, NeighborList(4, 0.3))


@pytest.mark.parametrize("charged", [False, True])
def test_run_coincident_sites_require_softening(device, argon_frame, n_atoms, charged):
    atoms = argon_frame["atoms"]
    for axis in "xyz":
        atoms[axis][1] = atoms[axis][0]
    if charged:
        atoms.insert("charge", np.ones(n_atoms))
        term = CoulSoft(2, 1)
    else:
        term = LJSoft(1, 1, 2)
    window = SoftCorePerturbation(term, NeighborList(2, 0.3), units="lj", device=device)
    result = window.run(argon_frame, 0, 0.5)
    assert result.energy_b > 0
    assert result.derivative_b > result.derivative_a > 0
    for axis in "xyz":
        np.testing.assert_array_equal(argon_frame["atoms"]["f" + axis], 0)
    with pytest.raises(RuntimeError, match="coincident"):
        window.run(argon_frame, 0.5, 1)
    with pytest.raises(RuntimeError, match="successful run"):
        term.dU_dlambda()
    with pytest.raises(RuntimeError, match="coincident"):
        window.run(argon_frame, 1, 0.5)
    assert window.run(argon_frame, 0, 0.5) == result
    if charged:
        argon_frame["atoms"]["charge"][:] = 0
        assert window.run(argon_frame, 1, 1) == (0,) * 5
    else:
        argon_frame["atoms"]["x"][1] += 1
        assert window.run(argon_frame, 0, 1).energy_b != result.energy_b


def test_run_rebuilds_for_new_neighbors(device, argon_frame):
    window = SoftCorePerturbation(LJSoft(1, 1, 2), NeighborList(2, 0.3), units="lj", device=device)
    assert window.run(argon_frame, 0.2, 0.7) == (0,) * 5
    atoms = argon_frame["atoms"]
    for axis in "xyz":
        atoms[axis][1] = atoms[axis][0]
    atoms["x"][1] += 1.2
    result = window.run(argon_frame, 0.2, 0.7)
    assert result.energy_b < result.energy_a < 0


_COUPLINGS = (0.0, 0.125, 0.125, 0.75, 1.0)
_MOVING = ((1, 0, 0), (0.75, 0.5, 0.25), (1.25, -0.25, 0.125), (0.875, 0.25, -0.375))


def _snapshot(step, d=(1, 0, 0), trajectory="moving"):
    frame = molpy.Frame()
    atv.units.annotate(frame, "lj")
    frame.meta["trajectory_id"] = trajectory
    frame.meta["step"] = step
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    for axis, component in zip("xyz", d, strict=True):
        atoms.insert(axis, np.array([5.0, 5.0 + component]))
    atoms.insert("mass", np.ones(2))
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
    atoms.insert("charge", np.array([1.0, -1.0]))
    frame["atoms"] = atoms
    return frame


@pytest.fixture(params=["LJ", "Coul"])
def switching(request):
    pair = atv.potentials.pair
    term = pair.LJSoft(1, 1, 3, alpha=0.5, p=2) if request.param == "LJ" else pair.CoulSoft(3, 1, alpha=0.5, p=2)
    return request.param, atv.perturbation.SoftCorePerturbation(term, atv.neighbor.NeighborList(3, 0.3), units="lj")


# Beutler et al., Chem. Phys. Lett. 222, 529 (1994), one leg, Python 3.12.3
# Decimal (65 digits). For _MOVING and _COUPLINGS, R^6 = |d|^6 + (1-lambda)^2/2,
# U = lambda [V(R)-V(3)], V = 4(R^-12-R^-6) or -1/R. Direct differentiation
# gives (U_A, U_B, B-A, dU_A/dlambda, dU_B/dlambda) and -grad_d U_B.
_MOVING_PINS = {
    "LJ": (
        (
            (0, -0.09941401963673731, -0.09941401963673731, -0.8834094471446501, -0.6931934544172029),
            (0.7002425326401974, 0, 0),
        ),
        (
            (-0.023106809449670595, -0.023106809449670595, 0, 0.17036226287566156, 0.17036226287566156),
            (1.3986659077375412, 0.932443938491694, 0.466221969245847),
        ),
        (
            (-0.0817955229650532, -0.518782079188592, -0.4369865562235388, -0.6654444910557775, -0.7125767383879141),
            (-1.6850242430745885, 0.3370048486149177, -0.16850242430745885),
        ),
        (
            (0.20629465415040837, 0.4451411043982329, 0.23884645024782453, 1.2306390776747858, 0.4451411043982329),
            (28.608998343247254, 8.173999526642072, -12.260999289963108),
        ),
    ),
    "Coul": (
        (
            (0, -0.07675998857706112, -0.07675998857706112, -0.6013219318507338, -0.6265693487175225),
            (-0.08564187497851501, 0, 0),
        ),
        (
            (-0.08226726068528525, -0.08226726068528525, 0, -0.6753064217388295, -0.6753064217388295),
            (-0.06760032401015559, -0.04506688267343706, -0.02253344133671853),
        ),
        (
            (-0.05458048440435534, -0.33485227876840806, -0.2802717943640527, -0.4395687811915317, -0.4519492498332299),
            (-0.4424705677423952, 0.08849411354847903, -0.04424705677423951),
        ),
        (
            (-0.5077208257415432, -0.6826676826681907, -0.17494685692664746, -0.7105337604320404, -0.6826676826681907),
            (-0.9176783370336346, -0.26219381058103847, 0.3932907158715577),
        ),
    ),
}


def _check_pin(actual, expected):
    expected = np.asarray(expected)
    tolerance = np.where(expected == 0, 1e-10, 1e-8 * np.abs(expected))
    assert np.all(np.abs(np.asarray(actual) - expected) <= tolerance), (actual, expected)


def test_switching_work_moving_dimer(switching):
    kind, window = switching
    frames = [_snapshot(17 + 7 * i, d) for i, d in enumerate(_MOVING)]
    result = window.switching_work(iter(frames), iter(_COUPLINGS))
    assert (result.trajectory_id, result.last_step, result.units_style) == ("moving", 38, "lj")
    _check_pin(result.total_work, {"LJ": -0.2975541256124516, "Coul": -0.5319786398677613}[kind])
    for i, (record, frame, (endpoints, force)) in enumerate(zip(result.steps, frames, _MOVING_PINS[kind], strict=True)):
        assert (record.trajectory_id, record.step) == ("moving", 17 + 7 * i)
        assert (record.lambda_a, record.lambda_b) == _COUPLINGS[i : i + 2]
        _check_pin(record.endpoints, endpoints)
        _check_pin(record.increment, endpoints[2])
        _check_pin(frame.meta["energy"], endpoints[1])
        forces = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
        _check_pin(forces, [-np.array(force), force])
        # Pair virial d ⊗ F_1 in xx, yy, zz, xy, xz, yz order.
        _check_pin(frame.meta["stress"], np.outer(_MOVING[i], force)[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
    assert result.steps[1].increment == 0
    with pytest.raises(AttributeError):
        result.steps[0].step = 0
    with pytest.raises(AttributeError):
        result.total_work = 0
