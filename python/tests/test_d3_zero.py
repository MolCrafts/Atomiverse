"""D3Zero through the borrowed CPU Evaluate binding."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")

import atomiverse as av
from atomiverse.scf import D3Zero


def _frame(numbers, xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(100)
    atoms = molpy.Block()
    if numbers is not None:
        atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for axis, column in zip("xyz", np.array(xyz, dtype=float).T):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    return frame


def test_set_evaluator_retains_temporary_and_returns_dimer_forces():
    assert av.D3Zero is D3Zero
    assert D3Zero().device == "cpu"
    driver = av.Evaluate(device="cpu", units="metal").set_evaluator(av.D3Zero())
    gc.collect()
    # simple-dftd3 1.7.0, molecular-d3-zero/dimer.xyz (Ha and Ha/Bohr).
    frame = _frame(
        [8, 1, 1, 8, 1, 1],
        [
            [0, 0, 0],
            [0.99, 0.05, -0.04],
            [-0.32, 0.90, 0.14],
            [2.73, 0.46, 0.27],
            [3.41, -0.17, 0.04],
            [2.94, 1.29, -0.18],
        ],
    )
    gradient = np.array(
        [
            [-9.27631034e-5, -1.62274270e-5, 6.24900017e-6],
            [1.36794185e-4, 5.36441947e-5, 1.10919129e-5],
            [-1.00752439e-4, 1.04314265e-6, -5.76934341e-7],
            [-3.75155007e-5, -2.93575857e-5, -1.46178389e-5],
            [4.92481059e-5, 5.74849406e-6, -1.66724838e-6],
            [4.49887522e-5, -1.48508186e-5, -4.78891393e-7],
        ]
    )
    for shift in (0, 1.25):
        np.asarray(frame["atoms"]["y"])[:] += shift
        driver.run(frame)
        assert frame.meta["energy"] / 27.211386245988 == pytest.approx(
            -0.0007451081249327047, abs=1e-8
        )
        forces = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
        np.testing.assert_allclose(
            -forces / 27.211386245988 / 1.8897261245650618, gradient, atol=1e-6, rtol=0
        )


@pytest.mark.parametrize("numbers", [[10], [6, 8]])
def test_run_without_pairs_returns_exact_zeros(numbers):
    frame = _frame(numbers, [[0, 0, 0], [32, 0, 0]][: len(numbers)])
    av.Evaluate(units="metal").set_evaluator(D3Zero()).run(frame)
    assert frame.meta["energy"] == 0
    for key in ("fx", "fy", "fz"):
        np.testing.assert_array_equal(frame["atoms"][key], 0)


@pytest.mark.parametrize("numbers", [None, [104]])
def test_run_requires_elemental_identity(numbers):
    frame = _frame(numbers, [[0, 0, 0]])
    with pytest.raises((ValueError, RuntimeError), match="atomic_number|elemental Z"):
        av.Evaluate(units="metal").set_evaluator(D3Zero()).run(frame)
