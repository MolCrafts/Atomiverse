"""Access to the molecular electrostatic potential after a DFTB2 evaluation."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

se = atv.semiempirical


@pytest.fixture
def water():
    atoms = {
        "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
        "x": np.array([0.0, 0.757, -0.742]),
        "y": np.array([0.0, 0.0, 0.062]),
        "z": np.array([0.0, 0.586, 0.612]),
    }
    frame = molpy.Frame({"atoms": atoms})
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    return frame


@pytest.mark.parametrize("sk", [se.DftbSkSet.mio, se.DftbSkSet.threeob])
def test_potential_uses_accepted_geometry_and_preserves_results(water, sk):
    method = se.DFTB2(sk, boundary=se.DftbBoundary.cluster)
    method.set_convergence(1e-11)
    points = np.array([[0.2, -0.4, 2.0], [-1.0, 0.3, -1.5]])
    method.calc_energy(water)
    energy = method.last_energy()
    charges = method.last_charges()
    atoms = water["atoms"]
    xyz = np.column_stack([atoms[axis] for axis in "xyz"])
    values = method.electrostatic_potential(positions=points)
    assert values.shape == (2,) and values.dtype == np.float64
    assert values[0] < 0 < values[1]
    assert method.last_energy() == energy == water.meta["energy"]
    np.testing.assert_array_equal(method.last_charges(), charges)
    np.testing.assert_array_equal(atoms["charge"], charges)
    shift = np.array([1.1, -0.2, 0.8])
    order = [2, 0, 1]
    for i, axis in enumerate("xyz"):
        np.testing.assert_array_equal(atoms[axis], xyz[:, i])
        atoms[axis][:] = xyz[order, i] + shift[i]
    atoms["atomic_number"][:] = atoms["atomic_number"][order]
    np.testing.assert_array_equal(method.electrostatic_potential(points), values)
    method.calc_forces(water)
    moved = method.electrostatic_potential(points[::-1] + shift)
    np.testing.assert_allclose(moved, values[::-1], atol=1e-9, rtol=0)


def test_potential_needs_converged_cluster_and_finite_off_nuclear_points(water):
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    point = [[0.0, 0.0, 1.0]]
    with pytest.raises(RuntimeError, match="converged cluster"):
        method.electrostatic_potential(point)
    method.calc_energy(water)
    saved = method.electrostatic_potential(point)
    for invalid in ([], [[0, 0, 0]], [[np.nan, 1, 1]], [[1, 2, np.inf]]):
        with pytest.raises(ValueError, match="DFTB2: supply"):
            method.electrostatic_potential(invalid)
    with pytest.raises(TypeError):
        method.electrostatic_potential([[1, 2]])
    np.testing.assert_array_equal(method.electrostatic_potential(point), saved)
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="converged cluster"):
        method.electrostatic_potential(point)
    with pytest.raises(RuntimeError, match="converge"):
        method.calc_energy(water)
    with pytest.raises(RuntimeError, match="converged cluster"):
        method.electrostatic_potential(point)
    lattice = se.DFTB2(se.DftbSkSet.mio)
    lattice.calc_energy(water)
    with pytest.raises(RuntimeError, match="converged cluster"):
        lattice.electrostatic_potential(point)


@pytest.mark.parametrize(
    "invalid",
    [
        np.array([[1, 2, 3 + 1j]], dtype=np.complex64),
        np.array([[1, complex(2, np.nan), 3]]),
        np.array([[complex(1, np.inf), 2, 3]]),
        [[1, 2, 3], [1, 2, np.complex128(3 - 1j)]],
    ],
    ids=["complex64", "imaginary-nan", "imaginary-infinity", "mixed-scalar-list"],
)
def test_potential_rejects_complex_coordinates(water, invalid):
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    method.calc_energy(water)
    point = [[1, 2, 3]]
    saved = method.electrostatic_potential(point)
    for dtype in (np.float32, np.float64):
        np.testing.assert_array_equal(method.electrostatic_potential(np.array(point, dtype=dtype)), saved)
    with pytest.raises((TypeError, ValueError)):
        method.electrostatic_potential(invalid)
    np.testing.assert_array_equal(method.electrostatic_potential(point), saved)
