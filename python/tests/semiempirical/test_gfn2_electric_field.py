"""GFN2-xTB molecular moments and static electric fields."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _BOX_FORCE, _GFN2_WATER, _make_h2_frame, _make_water_frame


def test_gfn2_molecular_matrices_are_independent_copies():
    method = atv.semiempirical.GFN2(charge=1, multiplicity=2, spin_scale=1.0)
    frame = _make_h2_frame(0.92)
    with pytest.raises(RuntimeError, match="calc_energy"):
        method.last_density_matrix()
    method.calc_energy(frame)
    saved = []
    for read in (method.last_density_matrix, method.last_overlap_matrix):
        matrix = read()
        assert matrix.shape == (2, 2) and matrix.dtype == np.float64
        original = matrix.copy()
        matrix.fill(np.nan)
        np.testing.assert_array_equal(read(), original)
        saved.append((read(), original))

    method.calc_forces(_make_h2_frame(1.2))
    for matrix, original in saved:
        np.testing.assert_array_equal(matrix, original)
    method.set_spin_polarization(0.0)
    for read in (method.last_density_matrix, method.last_overlap_matrix):
        with pytest.raises(RuntimeError, match="calc_energy"):
            read()


@pytest.mark.parametrize("entry", ["calc_energy", "calc_forces", "calc_stress", "run"])
@pytest.mark.parametrize("failure, error", [("none", TypeError), ("object", RuntimeError), ("units", ValueError)])
@pytest.mark.parametrize("getter", ["last_density_matrix", "last_overlap_matrix"])
def test_gfn2_matrices_rejected_frame(entry, failure, error, getter):
    method = atv.semiempirical.GFN2()
    frame = _make_h2_frame(0.92)
    target = method
    if entry == "run":
        target = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(2.0, 0.1))
        target.set_evaluator(method)
    bad = _make_h2_frame(1.2)
    bad.meta["units_style"] = "unknown"
    method.calc_energy(frame)
    read = getattr(method, getter)
    saved = read()
    with pytest.raises(error):
        getattr(target, entry)({"none": None, "object": object(), "units": bad}[failure])
    with pytest.raises(RuntimeError, match="calc_energy"):
        read()
    method.calc_forces(frame)
    np.testing.assert_array_equal(read(), saved)


@needs("ATV_BUILD_POTENTIALS")
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("getter", ["last_density_matrix", "last_overlap_matrix"])
def test_gfn2_matrices_follow_imported_rows(getter, mixed):
    # The second H lies in a different sort bin from O. Evaluate restores the input tags.
    xyz = np.array([[5.8, 5.0, 5.0], [6.557, 5.0, 5.586], [5.058, 5.062, 5.612]])
    frame = _make_water_frame(xyz, 20.0)
    frame.meta["units_style"] = "metal"
    tags = np.array([42, 7, 11], dtype=np.int32)
    frame["atoms"].insert("tag", tags.copy())
    frame["atoms"].insert("type_id", np.arange(3, dtype=np.uint64))
    frame["atoms"].insert("charge", np.zeros(3))
    method = atv.semiempirical.GFN2()
    method.calc_energy(frame)
    read = getattr(method, getter)
    original = read()
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(5.0, 0.1))
    if mixed:
        driver.set_evaluator(atv.potentials.GbHct([1.5] * 3, [0.8] * 3))
    driver.set_evaluator(method).run(frame)
    np.testing.assert_array_equal(frame["atoms"]["tag"], tags)
    np.testing.assert_array_equal(read(), original)


def test_gfn2_molecular_moments_require_a_converged_cluster():
    method = atv.semiempirical.GFN2()
    frame = _make_h2_frame(0.92)
    frame["atoms"]["atomic_number"][1] = 9
    lattice = atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice)
    for read in (lattice.last_dipole, lattice.last_quadrupole):
        with pytest.raises(RuntimeError, match="cluster"):
            read()
    for read in (method.last_dipole, method.last_quadrupole):
        with pytest.raises(RuntimeError, match="calc_energy"):
            read()
    method.calc_energy(frame)
    for read, size in ((method.last_dipole, 3), (method.last_quadrupole, 6)):
        values = read()
        assert values.shape == (size,)
        assert np.isfinite(values).all()
        values.fill(np.nan)
        assert np.isfinite(read()).all()

    method.set_electric_field([0.0, 0.0, 0.001])
    with pytest.raises(RuntimeError, match="calc_energy"):
        method.last_dipole()
    method.calc_forces(frame)
    assert np.isfinite(method.last_quadrupole()).all()
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="did not converge"):
        method.calc_energy(frame)
    with pytest.raises(RuntimeError, match="calc_energy"):
        method.last_quadrupole()


# tblite 0.8.0, GFN2-xTB singlepoint on the neutral closed-shell water in _GFN2_WATER (Å).
# 0 K, max-iter 250, accuracy 5e-4 (RMS 1e-8), molecular-multipoles and
# electric-field in atomic units. Result.get("energy") relative to zero field,
# "charges" and negative "gradient", using 27.211386245988 eV/Eh and
# 1.8897261245650618 Bohr/Å. Checked against accuracy 5e-5.
@pytest.mark.parametrize(
    "field,shift,charges,forces",
    [
        (
            [0.001, 0, 0],
            -0.014972279978628846,
            [-0.5634748322030823, 0.2832733574949322, 0.2802014747081465],
            [
                [0.08032388129629375, 0.4529605674374423, 0.04870543735886532],
                [0.029519514533540972, -0.1916464527058411, -0.02060714545224257],
                [-0.10984339582983438, -0.26131411473160293, -0.028098291906622882],
            ],
        ),
        (
            [0, 0.001, 0],
            -0.019195568409395698,
            [-0.5637982955891045, 0.2809556400616364, 0.28284265552746524],
            [
                [0.10132955834346363, 0.4311900437571046, 0.0508116739985725],
                [0.024872576986628033, -0.1716465130765869, -0.02067917937448196],
                [-0.12620213533009128, -0.25954353068051705, -0.03013249462409062],
            ],
        ),
    ],
)
def test_gfn2_electric_field(field, shift, charges, forces):
    method = atv.semiempirical.GFN2()
    method.set_convergence(1e-8)
    method.set_max_iter(250)
    method.calc_energy(_make_water_frame(_GFN2_WATER, _BOX_FORCE))
    e0 = method.last_energy()
    assert e0 == pytest.approx(-137.97132301792504, abs=1e-4, rel=0)
    method.set_electric_field(field)
    np.testing.assert_array_equal(method.electric_field, field)
    frame = _make_water_frame(_GFN2_WATER, _BOX_FORCE)
    result = method.calc_energy(frame)
    energy = method.last_energy()
    assert energy - e0 == pytest.approx(shift, abs=1e-4, rel=0)
    assert frame.meta["energy"] == energy
    assert result.energy_ha * 27.211386245988 == pytest.approx(energy, abs=1e-10, rel=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-4, rtol=0)
    frame = _make_water_frame(_GFN2_WATER, _BOX_FORCE)
    actual = method.calc_forces(frame)
    assert method.last_energy() == frame.meta["energy"] == energy
    np.testing.assert_allclose(method.last_charges(), charges, atol=1e-4, rtol=0)
    np.testing.assert_allclose(actual, forces, atol=1e-3, rtol=0)
    for k, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_array_equal(frame["atoms"][key], actual[:, k])


def test_gfn2_electric_field_reset():
    method = atv.semiempirical.GFN2()
    forces = method.calc_forces(_make_water_frame(_GFN2_WATER, _BOX_FORCE))
    energy = method.last_energy()
    charges = method.last_charges()
    method.set_electric_field((0.001, 0, 0))
    method.calc_energy(_make_water_frame(_GFN2_WATER, _BOX_FORCE))
    assert method.last_energy() != energy
    method.set_electric_field((0, 0, 0))
    assert math.isnan(method.last_energy())
    assert method.last_charges().size == 0
    assert method.last_scc_iterations() == 0
    assert method.last_scc_residual() == 0
    np.testing.assert_array_equal(method.calc_forces(_make_water_frame(_GFN2_WATER, _BOX_FORCE)), forces)
    np.testing.assert_array_equal(method.last_charges(), charges)
    assert method.last_energy() == energy


def test_gfn2_electric_field_uses_input_origin():
    # Translating a charge Q by t in a uniform field changes E by -Q F·t.
    method = atv.semiempirical.GFN2(charge=2)
    method.set_max_iter(250)
    method.set_electric_field((0, 0, 0.001))
    method.calc_energy(_make_water_frame(_GFN2_WATER, _BOX_FORCE))
    energy = method.last_energy()
    moved = _make_water_frame(_GFN2_WATER + np.array([0, 0, 1]), _BOX_FORCE)
    forces = method.calc_forces(moved)
    net = 2 * 0.001 * 27.211386245988 * 1.8897261245650618
    assert method.last_energy() - energy == pytest.approx(-net, abs=1e-7, rel=0)
    np.testing.assert_allclose(forces.sum(axis=0), [0, 0, net], atol=1e-7, rtol=0)
