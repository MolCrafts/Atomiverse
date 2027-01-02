"""Molecular CM5 results and their lifetime through the DFTB2 binding."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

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
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    return frame


@pytest.mark.parametrize("sk", [se.DftbSkSet.mio, se.DftbSkSet.threeob])
def test_cm5_is_a_snapshot_in_frame_order(sk, water):
    method = se.DFTB2(sk, boundary=se.DftbBoundary.cluster)
    empty = method.last_cm5_charges()
    assert empty.shape == (0,) and empty.dtype == np.float64 and empty.flags["W"]
    method.calc_energy(water)
    gross = method.last_charges()
    saved = method.last_cm5_charges()
    assert saved.shape == (3,) and saved.dtype == np.float64
    assert saved[0] < gross[0] < 0
    assert np.all(saved[1:] > gross[1:])
    other = method.last_cm5_charges()
    for values in (saved, gross, water["atoms"]["charge"]):
        assert not np.shares_memory(other, values)
    other[:] = 12
    np.testing.assert_array_equal(method.last_cm5_charges(), saved)
    np.testing.assert_array_equal(method.last_charges(), gross)
    np.testing.assert_array_equal(water["atoms"]["charge"], gross)
    order = [2, 0, 1]
    for key in ("atomic_number", "x", "y", "z"):
        water["atoms"][key][:] = water["atoms"][key][order]
    forces = method.calc_forces(water)
    np.testing.assert_allclose(method.last_cm5_charges(), saved[order], atol=1e-9, rtol=0)
    np.testing.assert_allclose(method.last_charges(), gross[order], atol=1e-9, rtol=0)
    control = se.DFTB2(sk, boundary=se.DftbBoundary.cluster)
    np.testing.assert_array_equal(forces, control.calc_forces(water))
    assert method.last_energy() == control.last_energy()
    assert method.last_scc_iterations() == control.last_scc_iterations()
    np.testing.assert_array_equal(method.last_charges(), water["atoms"]["charge"])


@pytest.mark.parametrize("entry", ["run", "calc_energy", "calc_forces", "calc_stress"])
@pytest.mark.parametrize("bad_frame, error", [(None, TypeError), (object(), RuntimeError)])
def test_cm5_invalid_frame_clears_results(water, entry, bad_frame, error):
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    target = method
    if entry == "run":
        target = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(2.0, 0.1)).set_evaluator(method)
    method.calc_energy(water)
    assert method.last_cm5_charges().size == 3
    with pytest.raises(error):
        getattr(target, entry)(bad_frame)
    assert method.last_charges().size == method.last_cm5_charges().size == 0
    assert method.last_scc_iterations() == 0
    assert np.isnan(method.last_energy())


@pytest.mark.parametrize("entry", ["calc_energy", "calc_forces", "calc_stress"])
@pytest.mark.parametrize("style, error", [("unknown", "unknown style"), ("lj", "explicit reference")])
def test_cm5_cleared_when_frame_import_or_conversion_fails(water, entry, style, error):
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    method.calc_energy(water)
    assert method.last_cm5_charges().size == 3
    water.meta["units_style"] = style
    with pytest.raises(ValueError, match=error):
        getattr(method, entry)(water)
    assert method.last_cm5_charges().size == method.last_charges().size == 0


@needs("ATV_BUILD_POTENTIALS")
def test_cm5_mixed_evaluators_keep_charges_in_frame_order(water):
    atoms = water["atoms"]
    # Place the second hydrogen in a different sort bin from the oxygen.
    for axis, offset in zip("xyz", (5.8, 5.0, 5.0), strict=True):
        atoms[axis][:] += offset
    tags = np.array([42, 7, 11], dtype=np.int32)
    atoms.insert("tag", tags.copy())
    atoms.insert("type_id", np.arange(3, dtype=np.uint64))
    atoms.insert("charge", np.zeros(3))

    gb = atv.potentials.GbHct([1.5] * 3, [0.8] * 3)
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(5.0, 0.1))
    driver.set_evaluator(gb).run(water)
    assert not np.array_equal(gb.radius_tags, tags)

    method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster)
    driver.set_evaluator(method).run(water)
    np.testing.assert_array_equal(water["atoms"]["tag"], tags)
    np.testing.assert_array_equal(method.last_charges(), water["atoms"]["charge"])
    standalone = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster)
    standalone.calc_energy(water)
    np.testing.assert_array_equal(method.last_charges(), standalone.last_charges())
    np.testing.assert_array_equal(method.last_cm5_charges(), standalone.last_cm5_charges())


@needs("ATV_BUILD_POTENTIALS")
@pytest.mark.parametrize("failure", ["missing_list", "invalid_units", "missing_charge"])
def test_cm5_mounted_failure_before_preparation_and_recovery(water, failure):
    method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster)
    method.set_solvation(se.GBSA(78.4, {1: 1.2, 6: 1.7, 8: 1.52}, 0))
    method.calc_energy(water)
    assert method.last_cm5_charges().size == 3
    water["atoms"]["atomic_number"][0] = 6
    driver = atv.Evaluate(units="metal").set_evaluator(method)
    if failure == "missing_list":
        with pytest.raises(RuntimeError, match="no neighbor list"):
            driver.run(water)
        driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.1))
    elif failure == "missing_charge":
        driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.1))
        driver.set_evaluator(atv.potentials.pair.CoulCut(5.0))
        del water["atoms"]["charge"]
        with pytest.raises(RuntimeError, match="PairCoulCut requires a charge column"):
            driver.run(water)
        water["atoms"].insert("charge", np.zeros(3))
    else:
        driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.1))
        water.meta["units_style"] = "unknown"
        with pytest.raises(ValueError, match="unknown style"):
            driver.run(water)
        water.meta["units_style"] = "metal"

    assert method.last_cm5_charges().size == method.last_charges().size == 0
    assert np.isnan(method.last_energy())
    assert method.last_scc_iterations() == 0
    driver.run(water)
    assert method.last_cm5_charges().size == method.last_charges().size == 3
    assert np.isfinite(method.last_energy())
    assert method.last_scc_iterations() > 0
    np.testing.assert_array_equal(method.last_charges(), water["atoms"]["charge"])


@needs("ATV_BUILD_POTENTIALS")
def test_cm5_mounted_preparation_failure_and_recovery(water):
    method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster)
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(5.0, 0.1)).set_evaluator(method)
    driver.run(water)
    gross = method.last_charges()
    cm5 = method.last_cm5_charges()
    assert gross.size == cm5.size == 3

    water["atoms"]["atomic_number"][0] = 7  # Neutral NH2 cannot be a singlet.
    with pytest.raises(RuntimeError, match="valence electron count"):
        driver.run(water)
    assert method.last_cm5_charges().size == method.last_charges().size == 0
    assert np.isnan(method.last_energy())
    assert method.last_scc_iterations() == 0

    water["atoms"]["atomic_number"][0] = 8
    driver.run(water)
    np.testing.assert_array_equal(method.last_charges(), gross)
    np.testing.assert_array_equal(method.last_cm5_charges(), cm5)


def test_cm5_failure_and_recovery(water):
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    method.calc_forces(water)
    saved = method.last_cm5_charges()
    water["atoms"]["x"][0] = np.nan
    with pytest.raises(ValueError, match="non-finite coordinate"):
        method.calc_energy(water)
    assert method.last_cm5_charges().size == method.last_charges().size == 0
    water["atoms"]["x"][0] = 0
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="converg"):
        method.calc_forces(water)
    assert method.last_cm5_charges().size == 0
    method.set_max_iter(50)
    method.calc_energy(water)
    np.testing.assert_array_equal(method.last_cm5_charges(), saved)


@pytest.mark.parametrize(
    "setter, value",
    [
        ("set_convergence", 1e-10),
        ("set_max_iter", 300),
        ("set_mixing", 0.2),
        ("set_spin", se.kDftbSpinConstantsPbeHa),
        ("set_predictor", 2),
        ("set_ewald", 12.0),
        ("set_electric_field", (0.0, 0.0, 0.01)),
        ("set_shell_resolved_scc", True),
        ("set_dispersion", se.DftbD3()),
        ("set_solvation", se.GBSA(78.4, {1: 1.2, 8: 1.52}, 0)),
        ("set_onsite_correction", [se.DftbOnsiteIntegral(1, [0], [0])]),
    ],
)
def test_cm5_invalidated_by_control_changes(water, setter, value):
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    method.calc_energy(water)
    assert method.last_cm5_charges().size == 3
    getattr(method, setter)(value)
    assert np.isnan(method.last_energy())
    assert method.last_scc_iterations() == 0
    assert method.last_cm5_charges().size == method.last_charges().size == 0


def test_cm5_preserved_by_unchanged_or_rejected_controls(water):
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    method.set_predictor(0)
    method.calc_forces(water)
    saved = method.last_cm5_charges()
    method.set_mixing(method.mix_beta)
    method.set_max_iter(method.max_iter)
    method.set_convergence(method.tol)
    method.set_k_points(method.k_points)
    method.set_predictor(0)
    method.reset_predictor()
    with pytest.raises(ValueError, match="max_iter"):
        method.set_max_iter(0)
    with pytest.raises(ValueError, match="reciprocal"):
        method.set_k_points(se.MonkhorstPack((2, 1, 1)))
    np.testing.assert_array_equal(method.last_cm5_charges(), saved)


@pytest.mark.parametrize("parallel", [True, False])
def test_cm5_onsite_table_changes(water, parallel):
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    hydrogen = se.DftbOnsiteIntegral(1, [0], [0])
    oxygen = se.DftbOnsiteIntegral(8, [0] * 4, [0] * 4)
    method.set_onsite_correction([hydrogen, oxygen])
    method.calc_energy(water)
    saved = method.last_cm5_charges()
    assert saved.size == 3
    method.set_onsite_correction([hydrogen, oxygen])
    np.testing.assert_array_equal(method.last_cm5_charges(), saved)
    method.set_onsite_correction([oxygen, hydrogen])
    np.testing.assert_array_equal(method.last_cm5_charges(), saved)

    uu, ud = [0.0] * 4, [0.0] * 4
    if parallel:
        uu[3] = 0.01
    else:
        ud[3] = 0.01
    method.set_onsite_correction([se.DftbOnsiteIntegral(8, uu, ud), hydrogen])
    assert method.last_cm5_charges().size == method.last_charges().size == 0


def test_lattice_has_only_mulliken_charges(water):
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.lattice)
    method.calc_energy(water)
    assert method.last_cm5_charges().shape == (0,)
    assert method.last_charges().shape == (3,)
    method.set_k_points(se.MonkhorstPack((2, 1, 1)))
    assert method.last_charges().size == 0
    assert np.isnan(method.last_energy())
    assert method.last_scc_iterations() == 0
