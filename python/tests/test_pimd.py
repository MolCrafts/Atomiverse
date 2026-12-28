"""Public Pimd binding and continuation contract."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_PATH")

from atomiverse.path import Pimd


def test_run_centroid_and_continuation(argon_frame):
    x = np.array(argon_frame["atoms"]["x"], copy=True)
    polymer = Pimd(5, 1.5, 0.05, 2, seed=29, k_external=39.948, units="lj")
    for n in (1, 2):
        polymer.run(argon_frame, n_blocks=1)
        np.testing.assert_allclose(argon_frame["atoms"]["x"], x * np.cos(0.1 * n), atol=1e-14)
        assert polymer.n_beads_count() == 5
        assert polymer.radius_of_gyration_sq() == polymer.mean_bead_spread() > 0
        assert polymer.spring_constant() == pytest.approx(39.948 * 5 * (3 * np.pi) ** 2)
        assert polymer.free_particle_rg2_analytic() > 0


def test_run_free_gyration_is_translation_invariant(argon_frame):
    atoms = argon_frame["atoms"]
    positions = {axis: np.array(atoms[axis], copy=True) for axis in "xyz"}
    radii = []
    for shift in (0.0, 1e12, 1e15):
        atoms = argon_frame["atoms"]
        for axis, values in positions.items():
            atoms.insert(axis, values + shift)
        argon_frame["atoms"] = atoms
        polymer = Pimd(units="lj")
        polymer.run(argon_frame, 1)
        radii.append(polymer.radius_of_gyration_sq())
        assert radii[-1] == polymer.mean_bead_spread() > 0
    np.testing.assert_allclose(radii, radii[0], rtol=1e-14, atol=0)


def test_run_rejects_replaced_frame(argon_frame, bonded_frame):
    polymer = Pimd(units="lj")
    polymer.run(argon_frame, 1)
    with pytest.raises(ValueError, match="same unchanged Frame"):
        polymer.run(bonded_frame, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"units": "bad"},
        {"n_beads": 1},
        {"temperature": 0},
        {"dt": float("inf")},
        {"k_external": -1},
    ],
)
def test_constructor_rejects_bad_inputs(kwargs):
    with pytest.raises(ValueError, match=r"unknown style|n_beads|temperature|dt|k_external"):
        Pimd(**kwargs)


def test_run_rejects_changed_inputs(argon_frame):
    polymer = Pimd(units="lj")
    polymer.run(argon_frame, 1)
    atoms = argon_frame["atoms"]
    atoms.insert("x", np.zeros(8))
    argon_frame["atoms"] = atoms
    with pytest.raises(ValueError, match="same unchanged Frame"):
        polymer.run(argon_frame, 1)


@pytest.mark.parametrize("tau", [0, -1, np.inf, np.nan])
def test_set_local_pile_rejects_invalid_time(tau):
    with pytest.raises(ValueError, match="tau_centroid"):
        Pimd(units="lj").set_local_pile(tau)


def test_local_pile_continues_same_stream(argon_frame):
    positions = {k: np.array(argon_frame["atoms"][k], copy=True) for k in "xyz"}

    def trajectory(seed, blocks):
        atoms = argon_frame["atoms"]
        for k, values in positions.items():
            atoms.insert(k, values.copy())
        argon_frame["atoms"] = atoms
        polymer = Pimd(3, 1.5, 0.003, 3, seed, 3, units="lj")
        polymer.set_local_pile(tau_centroid=0.04)
        for count in blocks:
            polymer.run(argon_frame, count)
        with pytest.raises(RuntimeError, match="before run"):
            polymer.set_local_pile(1)
        return np.r_[tuple(argon_frame["atoms"][k] for k in "xyz") + (polymer.radius_of_gyration_sq(),)]

    whole = trajectory(29, [3])
    np.testing.assert_array_equal(whole, trajectory(29, [1, 2]))
    assert not np.array_equal(whole, trajectory(30, [3]))
