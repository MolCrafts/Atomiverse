"""DFTB0 parameter selection, Frame results and neighbor-list bindings."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

s = atv.semiempirical
A = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.21, 0.04, -0.03],
        [-0.68, 1.17, 0.10],
        [-0.55, -0.93, 0.04],
        [-0.21, 2.02, 0.36],
        [-1.67, 1.13, -0.11],
    ]
)
B = A * [-1, -1, 1] + [0.45, 0.21, 3.26]
B[1] += [0.047, -0.021, 0.083]
B[4] += [-0.028, 0.036, -0.052]

# Same formamide energy as DFTB0.CalcForcesMatchesFormamideInEitherOrder (eV).
ENERGY = -233.74859746690154


def _frame(xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([6, 8, 7, 1, 1, 1] * (len(xyz) // 6), dtype=np.uint32))
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    return frame


def test_constructor_selects_tables():
    assert s.DFTB0().sk_set == s.DftbSkSet.mio
    assert s.DFTB0(sk_set=s.DftbSkSet.mio).sk_set == s.DftbSkSet.mio
    for args in ({"charge": 2}, {"electronic_temperature": 300.0}):
        with pytest.raises(ValueError, match="boundary=cluster"):
            s.DFTB0(boundary=s.DftbBoundary.lattice, sk_set=s.DftbSkSet.threeob, **args)


def test_threeob_lattice_mesh_results_and_invalidation():
    method = s.DFTB0(boundary=s.DftbBoundary.lattice, sk_set=s.DftbSkSet.threeob)
    assert method.sk_set == s.DftbSkSet.threeob
    assert method.neighbor_cutoff == 0
    frame = _frame(A + np.array([2.2, 1.7, 1.8]))
    frame.box = molpy.Box.cube(5.0)
    method.calc_energy(frame)
    assert method.last_eigenvalues().shape == (1, 15)
    for folded, rows in ((True, 2), (False, 3)):
        method.set_k_points(s.MonkhorstPack((3, 1, 1), time_reversal=folded))
        assert method.last_eigenvalues().size == 0
        assert method.calc_forces(frame).shape == A.shape
        assert method.last_eigenvalues().shape == (rows, 15)
        assert method.last_energy() == frame.meta["energy"]
        np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
        assert len(method.calc_stress(frame)) == 6
    for axis in "xyz":
        frame["atoms"][axis][1] = frame["atoms"][axis][0]
    with pytest.raises(ValueError, match="coincident"):
        method.calc_energy(frame)
    assert np.isnan(method.last_energy())
    assert method.last_eigenvalues().size == method.last_charges().size == 0
    np.testing.assert_array_equal(method.last_stress(), np.zeros(6))


@needs("ATV_BUILD_POTENTIALS")
def test_threeob_lattice_driver_uses_frame_length():
    frame = _frame(A)
    frame.box = molpy.Box.cube(5.0)
    method = s.DFTB0(boundary=s.DftbBoundary.lattice, sk_set=s.DftbSkSet.threeob)
    method.set_k_points(s.MonkhorstPack((3, 1, 1)))
    expected = method.calc_forces(frame)
    parent = atv.units.convert(frame, "electron")
    driver = atv.Evaluate(units="electron").set_evaluator(method)
    driver.set_neighbor(atv.neighbor.NeighborList(14.0, 0.3)).run(parent)
    assert 13.0 < method.neighbor_cutoff <= 14.0
    result = atv.units.convert(parent, "electronic")
    assert abs(result.meta["energy"] - frame.meta["energy"]) < 1e-5
    for axis, column in zip("xyz", expected.T, strict=True):
        np.testing.assert_allclose(result["atoms"]["f" + axis], column, atol=1e-4, rtol=0)

    metal = atv.units.convert(frame, "metal")
    short = atv.Evaluate(units="metal").set_evaluator(method)
    with pytest.raises(RuntimeError, match="interaction cutoff"):
        short.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3)).run(metal)
    driver = atv.Evaluate(units="metal").set_evaluator(method)
    driver.set_neighbor(atv.neighbor.NeighborList(7.4, 0.3)).run(metal)
    assert 7.39 < method.neighbor_cutoff <= 7.4
    assert abs(metal.meta["energy"] - frame.meta["energy"]) < 1e-5


@needs("ATV_BUILD_POTENTIALS")
@pytest.mark.parametrize("table, cutoff", [(s.DftbSkSet.mio, 10.98), (s.DftbSkSet.threeob, 13.98)])
def test_lattice_driver_accepts_exact_bohr_cutoff_after_angstrom(table, cutoff):
    frame = _frame(A)
    frame.box = molpy.Box.cube(5.0)
    method = s.DFTB0(boundary=s.DftbBoundary.lattice, sk_set=table)
    method.calc_energy(atv.units.convert(frame, "metal"))
    parent = atv.units.convert(frame, "electron")
    short = atv.Evaluate(units="electron").set_evaluator(method)
    with pytest.raises(RuntimeError, match="interaction cutoff"):
        short.set_neighbor(atv.neighbor.NeighborList(np.nextafter(cutoff, 0.0), 0.3)).run(parent)
    driver = atv.Evaluate(units="electron").set_evaluator(method)
    driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3)).run(parent)
    assert method.neighbor_cutoff == cutoff


def test_calc_forces_threeob():
    method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
    assert method.sk_set == s.DftbSkSet.threeob
    with pytest.raises(AttributeError):
        method.sk_set = s.DftbSkSet.mio
    frame = _frame(A)
    actual = method.calc_forces(frame)
    assert actual.shape == A.shape
    assert abs(method.last_energy() - ENERGY) < 1e-5
    assert frame.meta["energy"] == method.last_energy()
    assert len(method.last_charges()) == len(A)
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    for axis, column in zip("xyz", actual.T, strict=True):
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], column)


def test_calc_energy_preserves_forces_and_reports_spectrum():
    method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
    frame = _frame(A)
    frame["atoms"]["fx"] = np.arange(len(A), dtype=float)
    method.calc_energy(frame)
    assert abs(frame.meta["energy"] - ENERGY) < 1e-5
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    np.testing.assert_array_equal(frame["atoms"]["fx"], np.arange(len(A)))
    assert method.last_eigenvalues().shape == (1, 15)


def test_calc_forces_clears_results_after_coincidence():
    method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
    frame = _frame(A)
    old = method.calc_forces(frame)
    for axis in "xyz":
        frame["atoms"][axis][1] = frame["atoms"][axis][0]
    with pytest.raises(ValueError, match="coincident"):
        method.calc_forces(frame)
    assert np.isnan(method.last_energy())
    assert len(method.last_charges()) == 0
    assert method.last_eigenvalues().size == 0
    np.testing.assert_array_equal(frame["atoms"]["fx"], old[:, 0])


@needs("ATV_BUILD_POTENTIALS")
def test_driver_uses_parent_length_for_list():
    frame = atv.units.convert(_frame(A), "electron")
    method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
    driver = atv.Evaluate(units="electron")
    driver.set_neighbor(atv.neighbor.NeighborList(14.0, 0.3))
    driver.set_evaluator(method).run(frame)
    result = atv.units.convert(frame, "electronic")
    assert abs(result.meta["energy"] - ENERGY) < 1e-5


@needs("ATV_BUILD_POTENTIALS")
def test_oniom_uses_private_threeob_neighbors_with_link():
    # Replace the last H of formamide by a link cap at the same position.
    # ONIOM requests only a half list for the twelve parent atoms.
    term = s.QmmmOniom([atv.potentials.pair.LJTypeCoeff(1, 1, 0.016, 0.69)], 5.5)
    term.set_evaluator(s.DFTB0(sk_set=s.DftbSkSet.threeob))
    xyz = np.vstack((B, A))
    xyz[11] = xyz[8] + (xyz[11] - xyz[8]) / term.link_scale
    frame = atv.units.convert(_frame(xyz), "metal")
    frame["atoms"]["type_id"] = np.ones(12, np.uint64)
    frame["atoms"]["qm"] = np.array([0] * 6 + [1] * 5 + [0], np.uint64)
    bonds = molpy.Block()
    for key, value in {"atomi": 8, "atomj": 11, "type_id": 1}.items():
        bonds.insert(key, np.array([value], np.uint64))
    frame["bonds"] = bonds
    driver = atv.Evaluate(units="metal").set_evaluator(term)
    driver.set_neighbor(atv.neighbor.NeighborList(5.5, 0.3)).run(frame)
    assert term.last_n_links() == 1
    assert abs(term.last_high_energy() - ENERGY) < 1e-5


@needs("ATV_BUILD_POTENTIALS")
def test_neighbor_cutoff_before_build():
    assert s.DFTB0().neighbor_cutoff == 0
    assert s.DFTB0(boundary=s.DftbBoundary.lattice).neighbor_cutoff == 0
    method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
    with pytest.raises(AttributeError):
        method.neighbor_cutoff = 1.0
    driver = atv.Evaluate(units="metal").set_evaluator(method)
    driver.set_neighbor(atv.neighbor.NeighborList(method.neighbor_cutoff, 0.3))
    frame = _frame(A)
    driver.run(frame)
    assert abs(frame.meta["energy"] - ENERGY) < 1e-5
