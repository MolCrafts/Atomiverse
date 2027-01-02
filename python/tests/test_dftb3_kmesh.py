"""Public periodic DFTB3 interface. Numerical coverage lives in the C++ suite."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _dftb3 import _molecule

se = atv.semiempirical


@pytest.fixture
def water():
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("x", np.array([0.25, 1.23, -0.01]))
    atoms.insert("y", np.array([0.35, 0.37, 1.31]))
    atoms.insert("z", np.array([0.45, 0.42, 0.57]))
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame["atoms"] = atoms
    frame.box = molpy.Box(molpy.core.Cell.matrix([[4.8, 0.41, -0.27], [0.0, 4.9, 0.31], [0.0, 0.0, 5.1]]))
    return frame


@pytest.fixture
def method():
    model = se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.lattice)
    model.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    model.set_max_iter(200)
    model.set_convergence(1e-10)
    return model


def test_mio_lattice_rejects_electronic_temperature():
    with pytest.raises(ValueError, match="ThreeOb"):
        se.DFTB3(se.DftbSkSet.mio, se.DftbBoundary.lattice, electronic_temperature=300)


def test_calc_forces_at_weighted_k_points(method, water):
    method.set_k_points(se.KPointList([[0, 0, 0], [0.25, 0, 0]], [1, 3]))
    forces = method.calc_forces(water)
    assert method.last_electron_count() > 0
    assert water.meta["units_style"] == "electronic"
    assert water.meta["energy"] == pytest.approx(-110.77799091, abs=1e-5, rel=0)
    assert water["atoms"]["charge"].shape == (3,)
    assert forces.shape == (3, 3)
    np.testing.assert_array_equal(forces, np.column_stack([water["atoms"]["f" + axis] for axis in "xyz"]))
    with pytest.raises(TypeError):
        method.calc_energy(None)
    assert method.last_electron_count() == 0


def test_set_k_points_preserves_explicit_list_on_error(method):
    method.set_k_points(se.KPointList([[0.25, 0, 0], [-0.25, 0, 0]], [1, 2]))
    with pytest.raises(AttributeError):
        method.k_points = se.MonkhorstPack()
    with pytest.raises(ValueError, match="weight"):
        method.set_k_points(se.KPointList([[0, 0, 0], [0.25, 0, 0]], [-1, 2]))
    assert list(method.k_points.weights) == [1, 2]
    np.testing.assert_array_equal(method.k_points.points, [[0.25, 0, 0], [-0.25, 0, 0]])


def test_evaluate_requires_registered_neighbor_list(method, water):
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    assert tuple(method.k_points.mesh) == (3, 1, 1)
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        atv.Evaluate(units="metal").set_evaluator(method).run(atv.units.convert(water, "metal"))


@pytest.mark.parametrize("mesh", [(1, 1, 1), (2, 2, 2)])
@pytest.mark.parametrize("order", [se.DftbThirdOrder.full, se.DftbThirdOrder.diagonal])
def test_calc_stress_publishes_frame_units(method, water, mesh, order):
    method.set_third_order(order)
    method.set_k_points(se.MonkhorstPack(mesh))
    water["atoms"]["fx"] = np.ones(3)
    stress = np.asarray(method.calc_stress(water))
    np.testing.assert_array_equal(water["atoms"]["fx"], np.ones(3))
    assert stress.shape == (6,)
    assert np.all(np.isfinite(stress))
    assert water.meta["energy"] == pytest.approx(method.last_energy())
    assert water["atoms"]["charge"].shape == (3,)
    np.testing.assert_allclose(water.meta["stress"], stress * (4.8 * 4.9 * 5.1), atol=1e-12, rtol=0)
    for style, scale in (("metal", 1.602176634e6), ("electron", 1.602176634e11)):
        converted = atv.units.convert(water, style)
        np.testing.assert_allclose(method.calc_stress(converted), stress * scale, rtol=1e-10)
        restored = atv.units.convert(converted, "electronic")
        np.testing.assert_allclose(restored.meta["stress"], water.meta["stress"], atol=1e-12, rtol=0)


def test_calc_stress_recovers_gamma_after_explicit_sampling(method, water):
    gamma = method.calc_stress(water)
    method.set_k_points(se.KPointList([[0, 0, 0], [0.25, 0, 0]], [1, 3]))
    assert not np.allclose(method.calc_stress(water), gamma)
    method.set_k_points(se.MonkhorstPack())
    np.testing.assert_allclose(method.calc_stress(water), gamma, atol=1e-12, rtol=0)


@pytest.mark.parametrize("atm", [False, True])
def test_calc_stress_includes_periodic_dispersion(method, water, atm):
    bare = np.asarray(method.calc_stress(water))
    method.set_dispersion(se.DftbD3(periodic=True, three_body=atm, cutoff=8.0))
    forces = method.calc_forces(water).copy()
    charges = water["atoms"]["charge"].copy()
    stress = np.asarray(method.calc_stress(water))
    assert np.any(stress != bare)
    np.testing.assert_allclose(water.meta["stress"], stress * (4.8 * 4.9 * 5.1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(water["atoms"]["charge"], charges, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(np.column_stack([water["atoms"]["f" + axis] for axis in "xyz"]), forces)


def test_calc_stress_requires_threeob_lattice(water):
    for invalid in (se.DFTB3(se.DftbSkSet.threeob), se.DFTB3(se.DftbSkSet.mio)):
        with pytest.raises(ValueError, match="ThreeOb lattice"):
            invalid.calc_stress(water)


def test_diagonal_lattice_uses_image_rows(method, water):
    method.set_third_order(se.DftbThirdOrder.diagonal)
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        atv.Evaluate(units="metal").set_evaluator(method).run(atv.units.convert(water, "metal"))
    assert method.calc_forces(water).shape == (3, 3)
    assert np.asarray(method.calc_stress(water)).shape == (6,)
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    assert method.calc_forces(water).shape == (3, 3)


@pytest.mark.parametrize("mesh, diagonal", [(2, False), (1, True), (2, True)])
@pytest.mark.parametrize("cutoff, covered", [(None, False), (12.0, False), (13.0, True), (15.0, True)])
def test_evaluate_neighbor_coverage_for_water(method, water, mesh, diagonal, cutoff, covered):
    # A 13 Angstrom list covers the 24 Bohr Ewald radius and all CHNO
    # screening and orbital ranges. No phosphorus or sulfur is present.
    method.set_k_points(se.MonkhorstPack((mesh, 1, 1)))
    if diagonal:
        method.set_third_order(se.DftbThirdOrder.diagonal)
    driver = atv.Evaluate(units="metal").set_evaluator(method)
    if cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    frame = atv.units.convert(water, "metal")
    if not covered:
        with pytest.raises(RuntimeError, match=r"[Nn]eighbor|cutoff"):
            driver.run(frame)
    else:
        driver.run(frame)
        assert np.isfinite(frame.meta["energy"])


@pytest.mark.parametrize("mesh", [1, 2])
@pytest.mark.parametrize("covered", [False, True])
def test_evaluate_neighbor_coverage_for_phosphine(method, mesh, covered):
    # P-P screening reaches beyond 13 Angstrom, including periodic self images.
    frame = _molecule([15, 1, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.43], [1.41, 0.02, -0.13], [-0.16, 1.38, -0.17]])
    frame.box = molpy.Box.cube(7.0)
    frame = atv.units.convert(frame, "metal")
    method.set_k_points(se.MonkhorstPack((mesh, 1, 1)))
    cutoff = method.neighbor_cutoff if covered else 13.0
    driver = atv.Evaluate(units="metal").set_evaluator(method)
    driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    if covered:
        driver.run(frame)
        assert np.isfinite(frame.meta["energy"])
    else:
        with pytest.raises(RuntimeError, match=r"[Nn]eighbor|cutoff"):
            driver.run(frame)


def test_periodic_fermi_results():
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
    frame.box = molpy.Box.cube(7.2)
    method = se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, electronic_temperature=300)
    assert method.electronic_temperature == 300
    assert method.calc_forces(frame).shape == (2, 3)
    assert method.last_occupations().shape == (2,)
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    assert method.last_occupations().size == 0
    assert method.last_electron_count() == 0
    assert np.asarray(method.calc_stress(frame)).shape == (6,)
    assert method.last_occupations().shape == (4,)
    assert method.last_electron_count() == pytest.approx(2)
    assert method.last_entropy() > 0
    assert method.last_internal_energy() > method.last_energy() == pytest.approx(frame.meta["energy"])
    assert frame["atoms"]["charge"].shape == (2,)
    with pytest.raises(ValueError, match="weight"):
        method.set_k_points(se.KPointList([[0, 0, 0], [0.25, 0, 0]], [-1, 2]))
