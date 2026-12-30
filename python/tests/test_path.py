"""Public band construction, endpoint correspondence and budget exits."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_PATH")

import atomiverse as atv
import atomiverse.path
from atomiverse.path import NEB


def endpoint(x=2.5, tags=(41, 7), reverse=False, kind=0):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array(tags, dtype=np.int32))
    atoms.insert("x", np.array([x, 0.0] if reverse else [0.0, x]))
    for key in ("y", "z"):
        atoms.insert(key, np.zeros(2))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in (
        ("atomi", int(reverse)),
        ("atomj", int(not reverse)),
        ("type_id", kind),
    ):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def test_run_retains_evaluator_aligns_tags_and_reports_evaluated_image():
    start = endpoint(1.0)
    end = endpoint(tags=(7, 41), reverse=True)
    band = NEB(end, 3, 2.0)
    band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    assert band.run(start, 1) == band.iterations == 1
    assert not band.converged and band.climbing_image == -1
    middle = band.images[1]
    assert middle.meta["energy"] == pytest.approx(0.75**2)
    np.testing.assert_allclose(middle["atoms"]["x"], [0.0, 1.75])
    np.testing.assert_allclose(middle["atoms"]["fx"], [1.5, 0.0], atol=1e-14)
    np.testing.assert_array_equal(band.images[-1]["atoms"]["tag"], [41, 7])
    np.testing.assert_array_equal(start["atoms"]["x"], [0.0, 1.0])
    np.testing.assert_array_equal(end["atoms"]["x"], [2.5, 0.0])


@pytest.mark.parametrize("spacing", [1e-3, 1e-5])
def test_run_converges_at_harmonic_minimum_on_short_band(spacing):
    band = NEB(endpoint(1.0 + spacing), 3, 2.0, climb_after=0)
    band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    assert band.run(endpoint(1.0 - spacing), 1) == 1
    assert band.converged


@pytest.mark.parametrize(
    "kwargs",
    [{"ftol": float("nan")}, {"memory": 0}, {"max_step": 0}, {"climb_after": -1}],
)
def test_constructor_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError, match=r"spring_k|n_images"):
        NEB(endpoint(), 3, 1.0, **kwargs)


def test_run_rejects_invalid_inputs():
    band = NEB(endpoint(), 3, 1.0)
    with pytest.raises(TypeError):
        band.set_evaluator(object())
    with pytest.raises(ValueError, match="set_evaluator and max_iter"):
        band.run(endpoint(1.0), 1)
    band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    with pytest.raises(ValueError, match="set_evaluator and max_iter"):
        band.run(endpoint(1.0), 0)
    with pytest.raises(ValueError, match="tags"):
        band.run(endpoint(tags=(41, 8)), 1)
    with pytest.raises(RuntimeError, match="duplicate"):
        band.run(endpoint(tags=(41, 41)), 1)
    with pytest.raises(ValueError, match="bonds"):
        band.run(endpoint(kind=1), 1)
    with pytest.raises(ValueError, match="tangent"):
        band.run(endpoint(), 1)
    band.set_evaluator(atv.potentials.bond.Harmonic([], []))
    with pytest.raises(ValueError, match="bond type"):
        band.run(endpoint(1.0), 1)
    for field in ("units", "boxes", "identities"):
        start = endpoint(1.0)
        if field == "units":
            start.meta["units_style"] = "real"
        elif field == "boxes":
            start.box = molpy.Box.cube(22.0)
        else:
            start["atoms"].insert("atomic_number", np.ones(2, dtype=np.uint32))
        with pytest.raises(ValueError, match=field):
            band.run(start, 1)


def test_string_run_keeps_callable_and_isolates_frames():
    from atomiverse.path import StringMethod

    string = StringMethod(3, max_iter=2)
    with pytest.raises(RuntimeError):
        string.max_energy()
    with pytest.raises(RuntimeError):
        string.image(0)

    positions = []

    class Flat:
        def __call__(self, frame):
            assert string.n_images == 3
            assert "vx" not in frame["atoms"]
            positions.append(frame["atoms"]["x"][1])
            frame.meta["energy"] = 3.0
            for key in ("fx", "fy", "fz"):
                frame["atoms"][key] = np.zeros(2)
            frame.meta["note"] = "private"

    string.set_evaluator(Flat())
    start, end = endpoint(1.0), endpoint(3.0)
    assert string.run(start, end) == 1
    assert positions == [1, 2, 3, 1, 2, 3]
    assert string.converged and string.n_images == 3
    assert string.energy(1) == string.max_energy() == 3.0
    middle = string.image(1)
    np.testing.assert_array_equal(middle["atoms"]["x"], [0, 2])
    middle["atoms"]["x"] = np.ones(2)
    np.testing.assert_array_equal(string.image(1)["atoms"]["x"], [0, 2])
    np.testing.assert_array_equal(start["atoms"]["x"], [0, 1])
    np.testing.assert_array_equal(end["atoms"]["x"], [0, 3])
    assert "note" not in start.meta and "note" not in middle.meta
    with pytest.raises(IndexError):
        string.image(-1)
    with pytest.raises(IndexError):
        string.energy(3)
    string.run(start, endpoint(5.0))
    np.testing.assert_array_equal(string.image(1)["atoms"]["x"], [0, 3])


def test_string_rejects_a_function_that_moves_atoms():
    from atomiverse.path import StringMethod

    def moved(frame):
        frame.meta["energy"] = 3.0
        for key in ("x", "fx", "fy", "fz"):
            frame["atoms"][key] = np.ones(2)

    string = StringMethod(3, max_iter=2)
    string.set_evaluator(moved)
    with pytest.raises(ValueError, match="moved atoms"):
        string.run(endpoint(1.0), endpoint(3.0))


def test_string_callback_requires_fresh_output_and_propagates_errors():
    from atomiverse.path import StringMethod

    def incomplete(frame):
        frame.meta["energy"] = 1.0

    def failed(frame):
        raise LookupError("force unavailable")

    string = StringMethod(3)
    start = endpoint()
    start.meta["energy"] = 1.0
    for key in ("fx", "fy", "fz"):
        start["atoms"][key] = np.zeros(2)
    string.set_evaluator(incomplete)
    with pytest.raises(ValueError, match="forces"):
        string.run(start, endpoint(3.0))
    string = StringMethod(3)
    string.set_evaluator(failed)
    with pytest.raises(LookupError, match="force unavailable"):
        string.run(endpoint(), endpoint(3.0))
    with pytest.raises(RuntimeError):
        string.energy(0)


def test_string_run_rejects_inconsistent_endpoints():
    from atomiverse.path import StringMethod

    string = StringMethod(3)
    start, end = endpoint(), endpoint(3.0)
    end.box = molpy.Box.cube(22.0)
    with pytest.raises(ValueError, match="boxes"):
        string.run(start, end)
    for key in ("atomic_number", "type_id"):
        start, end = endpoint(), endpoint(3.0)
        start["atoms"][key] = np.array([1, 1], dtype=np.uint32)
        end["atoms"][key] = np.array([1, 2], dtype=np.uint32)
        with pytest.raises(ValueError, match="identities"):
            string.run(start, end)


def double_well(frame):
    """Sum of (x**2 - 1)**2 + (y**2 + z**2) / 2 over the atoms."""
    atoms = frame["atoms"]
    x, y, z = (np.asarray(atoms[key]) for key in "xyz")
    frame.meta["energy"] = float(np.sum((x**2 - 1) ** 2 + (y**2 + z**2) / 2))
    atoms["fx"], atoms["fy"], atoms["fz"] = -4 * x * (x**2 - 1), -y, -z


def growing_endpoints(y=0.0):
    frames = (endpoint(-1.0), endpoint(1.0))
    for frame, x in zip(frames, (-1.0, 1.0), strict=True):
        atoms = frame["atoms"]
        atoms.insert("fixed", np.array([1, 0], dtype=np.int32))
        atoms["x"] = np.array([-1.0, x])
        atoms["y"] = np.array([-0.0, y])
    return frames


def check_well_image(band, index, x, y, energy, fx):
    image = band.image(index)
    atoms = image["atoms"]
    np.testing.assert_array_equal(atoms["fixed"], [1, 0])
    for key, value in zip("xyz", (-1.0, -0.0, 0.0), strict=True):
        assert np.asarray(atoms[key])[:1].tobytes() == np.array([value]).tobytes()
    observed = (
        [atoms[k][1] for k in "xyz"]
        + [image.meta["energy"], band.energy(index)]
        + [atoms[k][1] for k in ("fx", "fy", "fz")]
    )
    for actual, expected in zip(observed, [x, y, 0, energy, energy, fx, -y, 0], strict=True):
        assert actual == pytest.approx(expected, rel=1e-8, abs=0 if expected else 1e-10)


def test_growing_string_controls_are_read_only():
    controls = {"spacing": 0.3, "step": 0.25, "max_iter": 2**32, "f_tol": 1 / 16}
    band = atv.path.GrowingString(**controls)
    for name, value in controls.items():
        assert getattr(band, name) == value
        with pytest.raises(AttributeError):
            setattr(band, name, 1)


def test_growing_string_callback_cannot_read_image_count():
    band = atv.path.GrowingString(1.0)

    def surface(frame):
        with pytest.raises(RuntimeError, match="already running"):
            _ = band.n_images
        double_well(frame)

    band.set_evaluator(surface)
    assert band.n_images == 0
    band.run(*growing_endpoints())
    assert band.n_images == 3


@pytest.mark.parametrize("spacing, half", [(0.25, 4), (0.3, 4), (0.5, 2), (1.0, 1)])
def test_growing_string_exact_barrier_and_equal_arc_samples(spacing, half):
    # Every path crosses x=0, V>=1. The x axis attains this bound with
    # zero normal force. Rational samples of V and -dV/dx at x=-1+i/4.
    energies = (0, 49 / 256, 9 / 16, 225 / 256, 1, 225 / 256, 9 / 16, 49 / 256, 0)
    forces = (0, -21 / 16, -3 / 2, -15 / 16, 0, 15 / 16, 3 / 2, 21 / 16, 0)
    start, end = growing_endpoints()
    band = atv.path.GrowingString(spacing=spacing, f_tol=1e-9)
    band.set_evaluator(double_well)
    assert band.run(start, end) == half
    assert band.joined and band.converged
    assert band.n_images == 2 * half + 1
    assert band.max_energy() - band.energy(0) == pytest.approx(1, rel=1e-8, abs=0)
    for i in range(band.n_images):
        j = i * (4 // half)
        check_well_image(band, i, j / 4 - 1, 0, energies[j], forces[j])
        if 0 < i < 2 * half:
            np.testing.assert_allclose(band.projected_force(i), np.zeros(6), rtol=0, atol=1e-10)
    for i, frame in ((0, start), (2 * half, end)):
        for key in "xyz":
            assert np.asarray(band.image(i)["atoms"][key]).tobytes() == np.asarray(frame["atoms"][key]).tobytes()
        with pytest.raises(IndexError):
            band.projected_force(i)


def test_growing_string_cap_returns_relaxed_fronts_in_path_order():
    # One step along -y at step=1/4 gives y=3/16 on both fronts.
    band = atv.path.GrowingString(0.25, step=0.25, max_iter=1)
    band.set_evaluator(double_well)
    assert band.run(*growing_endpoints(0.25)) == 1
    assert not band.joined and not band.converged and band.n_images == 4
    check_well_image(band, 0, -1, 1 / 4, 1 / 32, 0)
    check_well_image(band, 1, -3 / 4, 3 / 16, 107 / 512, -21 / 16)
    check_well_image(band, 2, 3 / 4, 3 / 16, 107 / 512, 21 / 16)
    check_well_image(band, 3, 1, 1 / 4, 1 / 32, 0)
    with pytest.raises(RuntimeError, match="joined"):
        band.projected_force(1)


@pytest.mark.parametrize("cap, steps, success", [(1, 1, False), (3, 3, True), (10, 3, True)])
def test_growing_string_judges_returned_projection(cap, steps, success):
    # Reflection symmetry keeps the middle at x=0. Its y halves each
    # step and must fall strictly below 1/16, including on the last sweep.
    band = atv.path.GrowingString(1.0, step=0.5, max_iter=cap, f_tol=1 / 16)
    band.set_evaluator(double_well)
    assert band.run(*growing_endpoints(0.25)) == steps
    assert band.joined and band.n_images == 3 and band.converged is success
    y = 0.25 * 2**-steps
    check_well_image(band, 1, 0, y, 1 + y * y / 2, 0)
    np.testing.assert_allclose(band.projected_force(1), [0, 0, 0, 0, -y, 0], rtol=1e-8, atol=0)


def test_growing_string_zero_tolerance_and_failed_rerun_clear_results():
    band = atv.path.GrowingString(0.5, max_iter=4, f_tol=0)
    band.set_evaluator(double_well)
    start, end = growing_endpoints()
    assert band.run(start, end) == 4
    assert band.joined and not band.converged and band.n_images == 5
    end.box = molpy.Box.cube(21.0)
    with pytest.raises(ValueError, match="boxes"):
        band.run(start, end)
    assert not band.joined and not band.converged and band.n_images == 0
    with pytest.raises(RuntimeError):
        band.max_energy()


def test_growing_string_redistributes_curved_join_before_projection():
    # The two outer segments have length sqrt(17)/8, the inner ones 1/2.
    # The first chord after redistribution is (1,-1/8), normal (1,8).
    band = atv.path.GrowingString(0.5, step=0.5, f_tol=2.0)
    band.set_evaluator(double_well)
    assert band.run(*growing_endpoints(0.25)) == 2
    assert band.joined and band.converged and band.n_images == 5
    t = (1 + 4 / np.sqrt(17)) / 2
    x, y = -1 + t / 2, 0.25 - t / 8
    fx = 4 * x * (1 - x * x)
    check_well_image(band, 1, x, y, (x * x - 1) ** 2 + y * y / 2, fx)
    p = (fx - 8 * y) / 65
    np.testing.assert_allclose(band.projected_force(1), [0, 0, 0, p, 8 * p, 0], rtol=1e-8, atol=0)
    np.testing.assert_allclose(band.projected_force(3), [0, 0, 0, -p, 8 * p, 0], rtol=1e-8, atol=0)


def neb_endpoint(xyz, fixed=None):
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(8.0)
    atoms = molpy.Block()
    n = len(xyz)
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint32))
    atoms.insert("mass", np.ones(n))
    for key, values in zip("xyz", np.asarray(xyz, float).T, strict=True):
        atoms.insert(key, values.copy())
    if fixed is not None:
        atoms.insert("fixed", np.array(fixed, np.int32))
    f["atoms"] = atoms
    return f


def check_band(band, energy, forces, climber):
    assert len(band.images) == 5
    assert band.climbing_image == climber
    actual = [np.column_stack([f["atoms"]["f" + k] for k in "xyz"]) for f in band.images]
    for observed, expected in ((actual, forces), ([f.meta["energy"] for f in band.images], energy)):
        mask = np.asarray(expected) != 0
        np.testing.assert_allclose(np.asarray(observed)[mask], np.asarray(expected)[mask], rtol=1e-8, atol=0)
        np.testing.assert_allclose(np.asarray(observed)[~mask], 0, rtol=0, atol=1e-10)


# Henkelman & Jónsson, JCP 113, 9978 and Henkelman et al., 9901 (2000).
# Equal chords eliminate the spring. Subtract (F·t)t once, twice at the
# climber, with t = (1, 1/2, 0)/sqrt(5/4) for the sloping well below.
@pytest.mark.parametrize("climbing", [False, True])
def test_neb_callable_projection(climbing):
    start = neb_endpoint([[-1, -0.25, 0]])
    end = neb_endpoint([[1, 0.75, 0]])
    band = NEB(end, 5, 2.0, climbing=climbing, climb_after=0)
    calls = []

    def surface(frame):
        calls.append(frame)
        double_well(frame)
        frame.meta["stress"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        frame.meta["private"] = 1

    band.set_evaluator(surface)
    assert band.run(start, 1) == band.iterations == 1
    assert not band.converged and len(calls) == len(set(map(id, calls))) == 5
    center = [0.2, -0.15, 0] if climbing else [0.1, -0.2, 0]
    check_band(
        band,
        [0.03125, 0.5625, 1.03125, 0.6875, 0.28125],
        [[[0, 0, 0]], [[-0.3, 0.6, 0]], [center], [[0.5, -1, 0]], [[0, 0, 0]]],
        2 if climbing else -1,
    )
    for i, f in enumerate(band.images):
        np.testing.assert_array_equal(f["atoms"]["x"], [i / 2 - 1])
        np.testing.assert_array_equal(f["atoms"]["y"], [i / 4 - 0.25])
        np.testing.assert_array_equal(f.meta["stress"], [1, 2, 3, 4, 5, 6])
        assert f.meta["energy_bond"] == 0 and "private" not in f.meta
    for f in (start, end):
        assert "fx" not in f["atoms"] and "energy" not in f.meta


def test_neb_callable_warmup_and_barrier():
    start = neb_endpoint([[-1, 0, 0]])
    band = NEB(neb_endpoint([[1, 0, 0]]), 5, 2, climb_after=2)
    band.set_evaluator(double_well)
    for budget, index in ((2, -1), (8, 2)):
        assert band.run(start, budget) == band.iterations == min(budget, 3)
        assert band.converged == (index == 2)
        check_band(band, [0, 0.5625, 1, 0.5625, 0], np.zeros((5, 1, 3)), index)
    assert band.images[2].meta["energy"] - band.images[0].meta["energy"] == 1


@pytest.mark.parametrize("climbing", [False, True])
def test_neb_lj_periodic_projection(climbing):
    # Minimum image d=(-1,t,0), t=-11/16+i/4. With s=(1+t²)^-3,
    # E=4[s(s-1)-sc(sc-1)], sc=2.5^-6. F_B=24s(2s-1)d/(1+t²).
    # Only B moves along y. A retains the full reaction.
    start = neb_endpoint([[0.25, 4, 4], [7.25, 3.3125, 4]])
    end = neb_endpoint([[0.25, 4, 4], [7.25, 4.3125, 4]])
    band = NEB(end, 5, 2, climbing=climbing, climb_after=0)
    band.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    assert band.run(start, 1) == 1 and not band.converged
    energy = [
        -0.8439704424320965,
        -0.9503279179600148,
        -0.33876380269003264,
        -0.029653446232329978,
        -0.7212568654278799,
    ]
    forces = np.zeros((5, 2, 3))
    forces[1:4, 0, 0] = [2.1754718142721132, 16.785732438340425, 23.07913611998463]
    forces[:, 1, 0] = -forces[:, 0, 0]
    forces[1:4, 0, 1] = [0.9517689187440496, 3.1473248321888296, -1.4424460074990393]
    if climbing:
        forces[3, 1, 1] = -1.4424460074990393
    check_band(band, energy, forces, 3 if climbing else -1)
    for f in band.images:
        assert f.meta["energy_pair"] == f.meta["energy"]
        assert f.meta["energy_bond"] == 0


@pytest.mark.parametrize("interior_x", [None, -0.125])
def test_neb_callable_sees_pair_positions_and_initial_image_flags(interior_x):
    # In an 8 Å cell, the first image wraps -0.25 to 7.75 for the pair list.
    start, end = [neb_endpoint([[1.5, 4, 4], [x, 4, 4]]) for x in (-0.25, 0.25)]
    for frame in (start, end):
        for key in ("ix", "iy", "iz"):
            frame["atoms"].insert(key, np.zeros(2, np.int32))
    seen = []

    def constant(frame):
        atoms = frame["atoms"]
        seen.append((atoms["x"][1], atoms["ix"][1]))
        frame.meta["energy"] = 1.0
        for key in ("fx", "fy", "fz"):
            atoms[key] = np.zeros(2)

    images = 3 if interior_x is None else [neb_endpoint([[1.5, 4, 4], [interior_x, 4, 4]])]
    band = NEB(end, images, 2, climbing=False)
    band.set_evaluator(constant)
    band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    band.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    band.run(start, 1)
    middle = 0.0 if interior_x is None else interior_x
    assert seen == [(7.75, 0), (middle % 8.0, 0), (0.25, 0)]
    np.testing.assert_array_equal([f["atoms"]["x"][1] for f in band.images], [-0.25, middle, 0.25])


def test_neb_anchored_lj_barrier():
    # The two mobile-anchor distances change from 2^(1/6) to 1.
    # Both shifts and the constant anchor-anchor interaction cancel.
    a = np.sqrt(2 ** (1 / 3) - 1)
    start, end = [neb_endpoint([[0.25, 3, 4], [0.25, 5, 4], [0.25 + t, 4, 4]], [1, 1, 0]) for t in (-a, a)]
    band = NEB(end, 5, 2, climb_after=0, ftol=1e-10)
    band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    band.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    for _ in range(2):
        assert band.run(start, 3) == 1 and band.converged
        check_band(
            band,
            [-2.012572764092, -1.152451082063619, -0.012572764092, -1.152451082063619, -2.012572764092],
            np.zeros((5, 3, 3)),
            2,
        )
        assert band.images[2].meta["energy"] - band.images[0].meta["energy"] == pytest.approx(2, rel=1e-8, abs=0)
        np.testing.assert_allclose(
            [f["atoms"]["x"][2] for f in band.images], 0.25 + a * np.linspace(-1, 1, 5), rtol=1e-8, atol=0
        )


@pytest.mark.parametrize("cutoff", [None, 2.4])
def test_neb_lj_requires_covering_list(cutoff):
    band = NEB(neb_endpoint([[0, 0, 0], [2, 0, 0]]), 5, 2)
    band.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    if cutoff is not None:
        band.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    with pytest.raises(RuntimeError, match=r"neighbor list|interaction cutoff"):
        band.run(neb_endpoint([[0, 0, 0], [1, 0, 0]]), 1)


def test_neb_pair_terms_share_list_across_cutoff():
    # r = 3, 2.5, 2, 1.5, 1. The first pair lies beyond cutoff + skin.
    start = neb_endpoint([[0, 0, 0], [3, 0, 0]])
    end = neb_endpoint([[0, 0, 0], [1, 0, 0]])
    band = NEB(end, 5, 2, climbing=False)
    for eps in (0.25, 0.75):
        band.set_evaluator(atv.potentials.pair.LJCut(eps, 1, 2.5))
    band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    band.run(start, 1)
    for i, f in enumerate(band.images):
        r = 3 - i / 2
        u, uc = r**-6, 2.5**-6
        energy = 0 if r >= 2.5 else 4 * (u * (u - 1) - uc * (uc - 1))
        assert f.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=1e-10 if energy == 0 else 0)
        assert f.meta["energy_pair"] == f.meta["energy"]


@pytest.mark.parametrize("failure", ["move", "missing", "raise", "reenter"])
def test_neb_callable_error_preserves_last_snapshot(failure):
    start = neb_endpoint([[-1, 0, 0]])
    band = NEB(neb_endpoint([[1, 0, 0]]), 5, 2, climb_after=0)
    fail = False

    def surface(frame):
        if fail:
            if failure == "raise":
                raise LookupError("surface failed")
            if failure == "move":
                frame["atoms"]["x"] = np.array([3.0])
            if failure == "missing":
                frame.meta["energy"] = 0.0
                return
            if failure == "reenter":
                band.run(start, 1)
        double_well(frame)

    band.set_evaluator(surface)
    band.run(start, 1)
    previous = band.images
    fail = True
    error = {"raise": LookupError, "reenter": RuntimeError}.get(failure, ValueError)
    with pytest.raises(error, match=r"surface failed|moved atoms|finite forces|already running"):
        band.run(start, 1)
    assert band.images is previous and band.converged and band.climbing_image == 2
    fail = False
    assert band.run(start, 1) == 1


def test_neb_bondless_input_checks():
    start = neb_endpoint([[-1, 0, 0]])
    end = neb_endpoint([[1, 0, 0]])
    band = NEB(end, 5, 2)
    with pytest.raises(TypeError):
        band.set_neighbor(object())
    with pytest.raises(ValueError, match="one evaluator per image"):
        band.set_evaluator([double_well])
    with pytest.raises(ValueError, match="distinct"):
        band.set_evaluator([double_well] * 5)
    band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    with pytest.raises(ValueError, match="bonds"):
        band.run(start, 1)
    start["atoms"]["tag"] = np.array([2], np.int32)
    with pytest.raises(ValueError, match="tags"):
        band.run(start, 1)


def test_neb_rejects_unaligned_higher_topology_and_nonfinite_coefficients():
    band = NEB(endpoint(), 3, 2)
    with pytest.raises(ValueError, match="finite K"):
        band.set_evaluator(atv.potentials.bond.Harmonic([np.nan], [1.0]))
    band.set_evaluator(atv.potentials.angle.Harmonic([1.0], [1.0]))
    with pytest.raises(ValueError, match="bond topology only"):
        band.run(endpoint(1.0), 1)


def test_neb_per_image_registration():
    band = NEB(neb_endpoint([[1, 0, 0]]), 5, 2, climb_after=0)
    with pytest.raises(TypeError, match="single parameter"):
        band.set_evaluator([atv.potentials.pair.LJCut(1, 1, 2.5) for _ in range(5)])
    seen = []
    band.set_evaluator([lambda f, i=i: (seen.append(i), double_well(f)) for i in range(5)])
    assert band.run(neb_endpoint([[-1, 0, 0]]), 1) == 1
    assert seen == list(range(5))


def test_neb_collects_callback_cycle():
    import gc
    import weakref

    class Surface:
        def __init__(self):
            self.band = NEB(neb_endpoint([[1, 0, 0]]), 5, 2)
            self.band.set_evaluator(self)

        def __call__(self, frame):
            double_well(frame)

    surface = Surface()
    ref = weakref.ref(surface)
    surface.band.run(neb_endpoint([[-1, 0, 0]]), 1)
    del surface
    gc.collect()
    assert ref() is None


def test_neb_neighbor_rejects_wrapped_anchor():
    start, end = [neb_endpoint([[-1, 0, 0], [x, 0, 0]], [1, 0]) for x in (0, 1)]
    band = NEB(end, 5, 2)
    band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    band.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    with pytest.raises(ValueError, match="wrapping"):
        band.run(start, 1)


def test_string_run_stops_early_with_large_budget():
    string = atomiverse.path.StringMethod(3, max_iter=2**32)
    string.set_evaluator(double_well)
    assert string.run(endpoint(-1.0), endpoint(1.0)) == 1
    assert string.converged


def test_string_projected_force_is_an_interior_snapshot():
    string = atomiverse.path.StringMethod(3, step=0.125, max_iter=1)
    string.set_evaluator(double_well)
    with pytest.raises(RuntimeError, match="run first"):
        string.projected_force(1)
    start, end = endpoint(-1.0), endpoint(1.0)
    for frame in (start, end):
        frame["atoms"]["y"] = np.array([0.5, 1.0])
    string.run(start, end)
    for i in (-1, 0, 2):
        with pytest.raises(IndexError):
            string.projected_force(i)
    snapshot = string.projected_force(1)
    snapshot[1] = 0
    assert string.projected_force(1) == [0, -0.5, 0, 0, -1, 0]
    np.testing.assert_array_equal(string.image(1)["atoms"]["fy"], [-0.4375, -0.875])
    for frame in (start, end):
        np.testing.assert_array_equal(frame["atoms"]["y"], [0.5, 1.0])
    string.run(endpoint(-1.0), endpoint(1.0))
    assert string.projected_force(1) == [0] * 6


@pytest.mark.parametrize(
    "method",
    [atomiverse.path.StringMethod]
    + ([atomiverse.path.CudaStringMethod] if hasattr(atomiverse.path, "CudaStringMethod") else []),
)
def test_string_takes_bond_evaluator(method):
    string = method(3, max_iter=1)
    with pytest.raises(RuntimeError):
        string.run(endpoint(), endpoint())
    string.set_evaluator(atv.potentials.bond.Harmonic(K=[2.0], r0=[2.0]))
    string.run(endpoint(2.5), endpoint(3.0))
    # E = K (r - r0)**2
    assert string.energy(0) == pytest.approx(0.5, rel=1e-6)
    assert string.energy(2) == pytest.approx(2.0, rel=1e-6)
    np.testing.assert_allclose(string.image(0)["atoms"]["fx"], [2, -2], rtol=1e-6)


def test_string_projected_force_retains_small_tangent_contribution():
    # All y chords are one. Opposing large forces in different tiles
    # leave a dot product of -2**-30, divided by 1024 in the projection.
    frames = []
    for offset in (-0.5, 0.5):
        frame = molpy.Frame()
        frame.meta["units_style"] = "metal"
        atoms = molpy.Block()
        y = np.zeros(1024)
        y[[0, 256, 512]] = [2**26, 2**-30, -(2**26)]
        atoms.insert("x", np.zeros_like(y))
        atoms.insert("y", y + offset)
        atoms.insert("z", np.zeros_like(y))
        frame["atoms"] = atoms
        frames.append(frame)
    string = atomiverse.path.StringMethod(3, max_iter=1)
    string.set_evaluator(double_well)
    string.run(*frames)
    assert string.projected_force(1)[-2] == 2**-40


_VECTORS = [(1, 0), (1, 0.75), (1.875, 1), (2, 1.5), (2.875, 0)]


def curved_image(index, kind=1):
    reverse = bool(index % 2)
    tags = (7, 41) if reverse else (41, 7)
    frame = endpoint(tags=tags, reverse=reverse, kind=kind)
    for key, delta in zip("xyz", (*_VECTORS[index], 0), strict=True):
        frame["atoms"].insert(key, 10 + np.array([0.5 if t == 7 else -0.5 for t in tags]) * delta)
    return frame


@needs("ATV_BUILD_CLASS2")
@pytest.mark.parametrize("climbing", [False, True])
def test_prescribed_quartic_band_first_evaluation(climbing):
    # Henkelman & Jónsson (2000), doi:10.1063/1.1323224 and CI doi:10.1063/1.1329672.
    # For v = r7-r41, q = |v|-2 and u the unit relative tangent, b=-4q(q²-1)v/|v|.
    # Project b along u and replace that component by |dv_next|-|dv_prev|
    # (k/2 = 1), or reverse it on the climber. At the peak u is parallel to
    # 3185 dv_next + 1665 dv_prev. Constants evaluated with 60-digit Decimal.
    energies = [-1, -207 / 256, -127 / 4096, -7 / 16, -3871 / 4096]
    forces = [
        (0, 0, 0),
        (0.282630624175043, -0.40674839309284486, 0),
        (-0.19637711842690283, -0.4513142613685016, 0) if climbing else (-0.1487736005337299, -0.39976516887906164, 0),
        (1.2138236321064614, 0.9552945284258454, 0),
        (0, 0, 0),
    ]
    frames = [curved_image(i) for i in range(5)]
    band = atv.path.NEB(frames[-1], frames[1:-1], 2.0, climbing=climbing, climb_after=0)
    bond = atv.potentials.bond
    band.set_evaluator(bond.Class2([bond.Class2Coeff(1, 2.0, -2.0, 0.0, 1.0)]))
    assert band.run(frames[0], 1) == band.iterations == 1
    assert not band.converged
    assert band.climbing_image == (2 if climbing else -1)
    for image, vector, energy, force in zip(band.images, _VECTORS, energies, forces, strict=True):
        atoms = image["atoms"]
        np.testing.assert_array_equal(atoms["tag"], [41, 7])
        assert image.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=0)
        for key, delta, component in zip("xyz", (*vector, 0), force, strict=True):
            np.testing.assert_array_equal(atoms[key], [10 - delta / 2, 10 + delta / 2])
            np.testing.assert_allclose(
                atoms["f" + key], [-component, component], rtol=1e-8, atol=0 if component else 1e-10
            )


def test_prescribed_harmonic_snapshots_and_restarts():
    start, mid, end = (curved_image(i, kind=0) for i in range(3))
    # Reverse the bond orientation as well as the atom order.
    mid["bonds"]["atomi"][0], mid["bonds"]["atomj"][0] = 0, 1
    band = atv.path.NEB(end, interior_images=(mid,), spring_k=2.0, climbing=False)
    band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    original = [f.copy() for f in (start, mid, end)]
    assert band.run(start, 4) == 4
    for source, saved in zip((start, mid, end), original, strict=True):
        for key in ("tag", "x", "y", "z"):
            np.testing.assert_array_equal(source["atoms"][key], saved["atoms"][key])
        assert "fx" not in source["atoms"]
    for index in (0, -1):
        for key in "xyz":
            np.testing.assert_array_equal(band.images[index]["atoms"][key], original[index]["atoms"][key])
            np.testing.assert_array_equal(band.images[index]["atoms"]["f" + key], [0, 0])
    mid["atoms"]["y"] = np.zeros(2)
    end["atoms"]["x"] = np.zeros(2)
    old = band.images
    old[1]["atoms"]["x"] = np.zeros(2)
    assert band.run(start, 1) == 1
    assert band.images[1].meta["energy"] == pytest.approx(0.25**2)
    for key in "xyz":
        np.testing.assert_array_equal(band.images[1]["atoms"][key], original[1]["atoms"][key][::-1])
        np.testing.assert_array_equal(band.images[-1]["atoms"][key], original[-1]["atoms"][key])
    successful = band.images
    with pytest.raises(ValueError, match="tags"):
        band.run(endpoint(tags=(41, 8)), 2)
    assert band.images is successful and band.iterations == 1


@pytest.mark.parametrize("pair", [0, 1, 2])
def test_prescribed_rejects_coincident_adjacent_images_after_alignment(pair):
    lengths = [1.0, 1.25, 1.5, 2.0]
    lengths[pair + 1] = lengths[pair]
    frames = [endpoint(x, (7, 41), True) if i % 2 else endpoint(x) for i, x in enumerate(lengths)]
    band = atv.path.NEB(frames[-1], frames[1:-1], 2.0)
    band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    with pytest.raises(ValueError, match=f"images {pair} and {pair + 1} coincide"):
        band.run(frames[0], 1)


def test_prescribed_requires_interior_images():
    with pytest.raises(ValueError, match="interior_images"):
        atv.path.NEB(endpoint(), [], 2.0)


@pytest.mark.parametrize(
    "change, error",
    [
        ("box", "boxes"),
        ("units", "units"),
        ("type", "identities"),
        ("species", "identities"),
        ("tags", "tags"),
        ("bond type", "bonds"),
        ("multiplicity", "bonds"),
        ("partner", "bonds"),
        ("count", "atom count"),
        ("reduced", "units"),
    ],
)
def test_prescribed_rejects_inconsistent_interior(change, error):
    start, mid, end = endpoint(1.0), endpoint(1.5), endpoint(2.0)
    if change == "box":
        mid.box = molpy.Box(molpy.core.Cell.matrix([[20.0, 0.1, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]))
    elif change == "units":
        mid.meta["units_style"] = "real"
    elif change == "type":
        mid["atoms"]["type_id"][1] = 2
    elif change == "species":
        mid["atoms"].insert("atomic_number", np.ones(2, dtype=np.uint32))
    elif change == "tags":
        mid["atoms"]["tag"][1] = 8
    elif change == "bond type":
        mid["bonds"]["type_id"][0] = 1
    elif change == "multiplicity":
        bonds = molpy.Block()
        for key in ("atomi", "atomj", "type_id"):
            bonds.insert(key, np.repeat(mid["bonds"][key], 2))
        mid["bonds"] = bonds
    elif change in ("partner", "count"):
        for f in (start, mid, end):
            if change == "count" and f is not mid:
                continue
            atoms = molpy.Block()
            for key in ("tag", "type_id", "x", "y", "z", "mass"):
                col = f["atoms"][key]
                value = np.asarray([15 if key == "tag" else 1], dtype=col.dtype)
                atoms.insert(key, np.concatenate((col, value)))
            f["atoms"] = atoms
        if change == "partner":
            mid["bonds"]["atomj"][0] = 2
    else:
        ref = atv.units.ReducedReference("argon", 6.6335209e-26, 3.4e-10, 1.654017e-21)
        for f in (start, mid, end):
            atv.units.annotate(f, "lj", reference=ref)
        mid.meta["units_lj_energy_j"] *= 2
    band = atv.path.NEB(end, [mid], 2.0)
    band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    with pytest.raises(ValueError, match=error):
        band.run(start, 1)


def test_prescribed_rejects_invalid_snapshots():
    with pytest.raises(RuntimeError, match="duplicate"):
        atv.path.NEB(endpoint(), [endpoint(tags=(41, 41))], 2.0)
    with pytest.raises(ValueError, match="finite"):
        atv.path.NEB(endpoint(), [endpoint(np.nan)], 2.0)
    mid = endpoint(1.5)
    mid.box = molpy.Box.cube(20.0, pbc=[True, False, True])
    with pytest.raises(RuntimeError, match="periodicity"):
        atv.path.NEB(endpoint(), [mid], 2.0)
    atoms = molpy.Block()
    for key in ("x", "y", "z"):
        atoms.insert(key, mid["atoms"][key])
    mid["atoms"] = atoms
    with pytest.raises(ValueError, match=r"atoms\.tag"):
        atv.path.NEB(endpoint(), [mid], 2.0)


def test_prescribed_curved_step_aligns_fixed_rows_by_tag():
    start, mid, end = endpoint(1.0), endpoint(1.0, (7, 41), True), endpoint(2.0)
    for frame in (start, mid, end):
        frame["atoms"].insert("fixed", (frame["atoms"]["tag"] == 41).astype(np.int32))
    mid["atoms"]["y"] = np.array([0.75, 0.0])
    end["atoms"]["y"] = np.array([0.0, 0.75])
    band = atv.path.NEB(end, [mid], 2.0, climbing=False)
    band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    assert band.run(start, 2) == 2
    # At r=1.25 the forward tangent is +x. The spring supplies 2(1-0.75)
    # along x and the harmonic force supplies -2(0.25)(0.75/1.25) along y.
    # The 0.05 cap scales this first step by 0.1.
    atoms = band.images[1]["atoms"]
    np.testing.assert_array_equal(atoms["fixed"], [1, 0])
    np.testing.assert_allclose(atoms["x"], [0, 1.05], rtol=1e-8, atol=0)
    np.testing.assert_allclose(atoms["y"], [0, 0.72], rtol=1e-8, atol=0)
    assert atoms["fx"][0] == atoms["fy"][0] == 0


def test_prescribed_rejects_mismatched_interior_mask():
    start, mid, end = endpoint(1.0), endpoint(1.5), endpoint(2.0)
    for frame in (start, mid, end):
        frame["atoms"].insert("fixed", np.array([0, 1] if frame is mid else [1, 0], np.int32))
    band = atv.path.NEB(end, [mid], 2.0)
    band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    with pytest.raises(ValueError, match="fixed"):
        band.run(start, 1)


def test_neb_run_matches_fixed_rows_by_tag():
    start = endpoint(1.0)
    end = endpoint(2.5, tags=(7, 41), reverse=True)
    start["atoms"].insert("fixed", np.array([1, 0], np.int32))
    end["atoms"].insert("fixed", np.array([0, 1], np.int32))
    start["atoms"]["y"] = np.array([-0.0, 0.0])
    end["atoms"]["y"] = np.array([0.0, -0.0])
    for flags in ([0, 1], [1, 0]):
        end["atoms"]["fixed"] = np.array(flags, np.int32)
        band = atv.path.NEB(end, 5, 2.0, climbing=False)
        band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
        if flags[0]:
            with pytest.raises(ValueError, match="fixed"):
                band.run(start, 1)
            continue
        assert band.run(start, 1) == 1
        assert band.converged
        for i, image in enumerate(band.images):
            atoms = image["atoms"]
            np.testing.assert_array_equal(atoms["fixed"], [1, 0])
            np.testing.assert_array_equal(atoms["tag"], [41, 7])
            np.testing.assert_array_equal(atoms["x"], [0.0, 1 + 0.375 * i])
            assert np.signbit(atoms["y"][0])
            np.testing.assert_array_equal(atoms["fx"], [0, 0])
        np.testing.assert_array_equal(start["atoms"]["x"], [0, 1])
        np.testing.assert_array_equal(end["atoms"]["x"], [2.5, 0])
        np.testing.assert_array_equal(end["atoms"]["fixed"], [0, 1])


@pytest.mark.parametrize("method", ["neb", "string", "growing-string"])
@pytest.mark.parametrize("invalid", ["missing", "flags", "dtype", "all", "position", "axes"])
def test_run_rejects_invalid_fixed_rows(method, invalid):
    start, end = endpoint(1.0), endpoint(3.0)
    flags = [1, 1] if invalid == "all" else [1, 0]
    end["atoms"].insert("fixed", np.array(flags, np.int32))
    if invalid != "missing":
        dtype = np.float64 if invalid == "dtype" else np.int32
        start["atoms"].insert("fixed", np.array([2, 0] if invalid == "flags" else flags, dtype))
    if invalid == "position":
        start["atoms"]["x"] = np.array([0.1, 1.0])
    if invalid == "axes":
        start["fixed_axes"] = molpy.Block()
    evaluator = atv.potentials.bond.Harmonic([1.0], [1.0])
    if method == "neb":
        band = atv.path.NEB(end, 3, 2.0, climbing=False)
        last = 1
    else:
        band = atv.path.StringMethod(3, max_iter=1) if method == "string" else atv.path.GrowingString(0.5)
        last = end
    band.set_evaluator(evaluator)
    with pytest.raises((RuntimeError, ValueError), match=r"fixed|int32"):
        band.run(start, last)


def test_string_run_locks_rows_at_every_evaluation():
    start, end = endpoint(-1.0), endpoint(1.0)
    for frame in (start, end):
        frame["atoms"].insert("fixed", np.array([1, 0], np.int32))
        frame["atoms"]["y"] = np.array([0.1, 1.0])
        frame["atoms"]["z"] = np.array([-0.0, 0.0])
    seen = []

    def surface(frame):
        atoms = frame["atoms"]
        assert atoms["y"][0] == 0.1 and np.signbit(atoms["z"][0])
        seen.append(atoms["y"][1])
        double_well(frame)

    string = atv.path.StringMethod(3, step=0.125, max_iter=2, f_tol=0)
    string.set_evaluator(surface)
    assert string.run(start, end) == 2
    assert seen[1::3] == [1, 0.875, 0.875**2]
    assert string.projected_force(1) == [0, 0, 0, 0, -0.875, 0]
    for i in range(3):
        atoms = string.image(i)["atoms"]
        np.testing.assert_array_equal(atoms["fixed"], [1, 0])
        assert np.signbit(atoms["z"][0]) and atoms["y"][0] == 0.1
        assert atoms["fy"][0] == -0.1
    for frame in (start, end):
        np.testing.assert_array_equal(frame["atoms"]["y"], [0.1, 1.0])
