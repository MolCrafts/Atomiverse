"""Coherent amplitudes and signed singlet transport on prescribed paths."""

import gc
import weakref

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")

HBAR = 0.6582119569509065  # eV fs


def water(dx=0.0, speed=0.0, units="electronic", missing=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("tag", np.array([1, 2, 3], dtype=np.int32))
    xyz = np.array([[0.0, 0.0, 0.0], [0.92 + dx, 0.12, 0.25], [-0.34, 0.81, 0.39]])
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
        if key != missing:
            atoms.insert("v" + key, np.array([0.0, speed if key == "x" else 0.0, 0.0]))
    frame["atoms"] = atoms
    return frame


def constant(frame):
    # Tully amplitude equation with B² = (1.25 / fs)² I after removing 2ℏ / fs.
    frame.meta["energy"] = -1.0
    return [HBAR, 3 * HBAR], [[0, 0.75], [-0.75, 0]], np.eye(2)


def test_constructor_properties_are_read_only_and_amplitudes_are_copied():
    initial = np.array([0.6j, 0.8])
    method = atv.scf.AdiabaticPropagation(constant, initial)
    assert method.evaluator is constant
    with pytest.raises(AttributeError):
        method.evaluator = constant
    with pytest.raises(AttributeError):
        method.initial_amplitudes = initial
    amplitudes = method.initial_amplitudes
    np.testing.assert_array_equal(amplitudes, initial)
    amplitudes[:] = 0
    np.testing.assert_array_equal(method.initial_amplitudes, initial)
    np.testing.assert_array_equal(method.run([water()], [0])[0], initial)


def test_bound_evaluator_lives_with_propagator_and_cycle_is_collectible():
    class Model:
        def evaluate(self, frame):
            return [0, 1], np.zeros((2, 2)), np.eye(2)

    model = Model()
    owner = weakref.ref(model)
    model.path = path = atv.scf.AdiabaticPropagation(model.evaluate, [1, 0])
    del model
    gc.collect()
    assert path.evaluator.__self__ is owner()
    del path
    gc.collect()
    assert owner() is None


def test_run_exact_population_and_complex_coherence():
    frame = water()
    frame.meta["energy"] = 10.0
    method = atv.scf.AdiabaticPropagation(constant, [1, 0])
    times = [0.0, np.pi / 5]
    c = method.run([frame, frame], times)
    assert frame.meta["energy"] == 10.0
    assert c.dtype == np.complex128
    np.testing.assert_array_equal(c[0], [1, 0])
    c[1] = np.nan
    other = method.run([frame, frame], times)
    del method
    gc.collect()
    np.testing.assert_allclose(abs(other[-1]) ** 2, [0.82, 0.18], atol=1e-10, rtol=0)
    assert abs(other[-1, 0] * other[-1, 1].conj() - (0.30 + 0.24j)) < 1e-10


def test_run_tracks_three_noncommuting_levels_across_flips_and_permutations():
    frames = [water(dx=i) for i in range(5)]
    times = [0, 0.2, 0.25, 0.6, 0.9]
    initial = np.array([0.6j, 0.8, 0.0])

    def model(frame):
        x = frame["atoms"]["x"][1]
        tau = np.array([[0, x, -0.25], [-x, 0, 0.5], [0.25, -0.5, 0]])
        return np.array([1.0, 2.0 + x, 7.0]), tau, np.eye(3)

    def changed(frame):
        e, tau, q = model(frame)
        k = int(frame["atoms"]["x"][1])
        p = np.roll(q, k, axis=1) * [(-1) ** k, (-1) ** (k // 2), 1]
        return np.diag(p.T @ np.diag(e) @ p), p.T @ tau @ p, q @ p

    method = atv.scf.AdiabaticPropagation(changed, initial)
    del changed
    gc.collect()
    expected = atv.scf.AdiabaticPropagation(model, initial).run(frames, times)
    actual = method.run(frames, times)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.sum(abs(actual) ** 2, axis=1), 1, atol=1e-10, rtol=0)


@pytest.mark.parametrize("initial", [[], [0, 0], [1, 1j], [np.nan], [np.inf]])
def test_constructor_rejects_invalid_norm(initial):
    with pytest.raises(ValueError, match="normalized"):
        atv.scf.AdiabaticPropagation(constant, initial)


@pytest.mark.parametrize("times", [[], [0], [0, 0], [0, -1], [np.nan, 1], [0, np.inf]])
def test_run_rejects_invalid_times(times):
    method = atv.scf.AdiabaticPropagation(constant, [1, 0])
    with pytest.raises(ValueError, match="time"):
        method.run([water(), water()] if times else [], times)


@pytest.mark.parametrize("key", ["x", "y", "z"])
def test_run_requires_complete_velocity(key):
    with pytest.raises(ValueError, match="vx"):
        atv.scf.AdiabaticPropagation(constant, [1, 0]).run([water(missing=key)], [0])


def test_run_rejects_nonfinite_velocity_and_reordered_atoms():
    method = atv.scf.AdiabaticPropagation(constant, [1, 0])
    with pytest.raises(ValueError, match="finite"):
        method.run([water(speed=np.nan)], [0])
    other = water()
    other["atoms"].insert("tag", np.array([1, 3, 2], dtype=np.int32))
    with pytest.raises(ValueError, match="order"):
        method.run([water(), other], [0, 1])


@pytest.mark.parametrize(
    "data",
    [
        ([1], np.zeros((2, 2)), np.eye(2)),
        ([1, np.nan], np.zeros((2, 2)), np.eye(2)),
        ([1, 2], np.zeros((1, 2)), np.eye(2)),
        ([1, 2], [[0, 0], [np.inf, 0]], np.eye(2)),
        ([1, 2], np.zeros((2, 2)), np.ones((2, 2))),
        ([1, 2], np.zeros((2, 2)), np.eye(3)),
        ([1, 2], np.zeros((2, 2)), np.eye(2) * 1j),
    ],
)
def test_run_rejects_invalid_model(data):
    with pytest.raises(ValueError, match=r"energies|coupling|state column|model arrays"):
        atv.scf.AdiabaticPropagation(lambda _: data, [1, 0]).run([water()], [0])


def test_run_rejects_lost_root():
    def rotated(frame):
        q = np.eye(2) if frame["atoms"]["x"][1] < 1 else np.array([[1, 1], [-1, 1]]) / np.sqrt(2)
        return [0, 1], np.zeros((2, 2)), q

    with pytest.raises(RuntimeError, match="ambiguous"):
        atv.scf.AdiabaticPropagation(rotated, [1, 0]).run([water(), water(0.2)], [0, 1])


# PySCF 2.15.1 RHF/STO-3G on water() in Å. e_tot and negative nuclear
# gradient converted with 27.211386245988 eV/Ha, 1.8897261245650618 Bohr/Å.
# Four lowest singlets from TDA.get_ab()[0] (dense eigh). Contract normalized
# CIS amplitudes with determinants of cross-geometry MO overlaps at H1 x ±0.002 Å.
# The antisymmetric part of the centered difference times 0.01 Å/fs gives |τ01|.
ENERGY = -2039.8599501756285
FORCES = [
    [-0.8380632146494118, -1.3147021983955538, -0.9083349595024305],
    [2.0193156158861743, -0.2122998600303429, 0.28013837596951957],
    [-1.1812524012369452, 1.5270020584258026, 0.6281965835328538],
]
EXCITATIONS = np.array([13.331670723554744, 14.752034014403856])
COUPLING = 0.09314584808357688


def test_run_preserves_reference_and_stationary_frame():
    frame = water()
    rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.set_convergence(rhf.tol, residual=1e-10)
    forces = rhf.calc_forces(frame)
    energy = frame.meta["energy"]
    cis = atv.scf.TDA(rhf)
    roots = cis.solve(2).energy_ev
    np.testing.assert_allclose(energy, ENERGY, rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces, FORCES, rtol=1e-8, atol=0)
    np.testing.assert_allclose(roots, EXCITATIONS, rtol=1e-8, atol=0)
    initial = np.array([0.8, 0.6j])
    path = atv.scf.AdiabaticPropagation(cis, initial)
    assert path.evaluator is cis
    times = np.array([0, 0.1, 0.3])
    c = path.run([frame] * len(times), times)
    expected = initial * np.exp(-1j * times[:, None] * EXCITATIONS / HBAR)
    np.testing.assert_allclose(c, expected, atol=1e-8, rtol=0)
    path.run([frame, water(0.001, 0.01)], [0, 0.1])
    assert frame.meta["energy"] == energy
    np.testing.assert_array_equal(np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]), forces)
    np.testing.assert_array_equal(cis.solve(2).energy_ev, roots)


def test_run_molecular_velocity_projection_and_reference_lifetime():
    rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.set_convergence(rhf.tol, residual=1e-10)
    path = atv.scf.AdiabaticPropagation(atv.scf.TDA(rhf), [1, 0])
    del rhf
    gc.collect()
    # Repeat the same endpoint to isolate the constant two-level generator.
    frame = water(speed=0.01)
    dt = 0.2
    c = path.run([frame, frame], [0, dt])
    omega = np.hypot((EXCITATIONS[1] - EXCITATIONS[0]) / (2 * HBAR), COUPLING)
    observed = abs(c[-1, 1]) * omega / np.sin(omega * dt)
    assert abs(observed - COUPLING) < 1e-8
    times = np.array([0, 0.1, 0.2])
    moving = path.run([water(0.01 * t, 0.01) for t in times], times)
    metal = path.run([water(0.01 * t, 10.0, "metal") for t in times], times)
    np.testing.assert_allclose(metal, moving, atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.sum(abs(moving) ** 2, axis=1), 1, atol=1e-10, rtol=0)
