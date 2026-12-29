"""Fixed-source Applequist polarization via the public Evaluate path."""

import gc
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_HF", "ATV_BUILD_SEMIEMPIRICAL", "ATV_BUILD_POTENTIALS")

# Python 3.12.3 decimal 1.70, 65 digits. Applequist et al., JACS 94, 2952 (1972)
# and Thole, Chem. Phys. 59, 341 (1981). Direct 9x9 elimination with bare
# fields, t=(a*r)^3/0.85 or no damping. Sources [1,2,.23,-.31,.12] e,
# coordinates below in Å, no LJ, links or internal energies. K=8.9875517923e9
# *1.602176634e-19/1e-10, cross K=27.211386245988/1.8897261245650618.
# Central differences of the re-solved energy at 5e-16 Å and 1e-15 Å
# agree within 1e-24 eV/Å. Rows ordered by y shift (0, .37), then a (.39, 0).
# Columns U_pol, U_total [eV], mu_MM [e Å], F_pol, F_total [eV/Å], xyz per row.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/qmmm_polarizable.npy")
_XYZ = np.array([[0.0, 0.0, 0.0], [1.1, -0.3, 0.4], [2.4, 1.1, -0.4], [0.25, 2.2, 0.8], [-0.6, -0.75, 2.2]])
_CHARGES = [0.0, 0.0, 0.23, -0.31, 0.12]


def molecule(omit=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, column in zip("xyz", _XYZ.T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("atomic_number", np.array([1, 2, 8, 8, 8], np.uint64))
    atoms.insert("type_id", np.ones(5, np.uint64))
    if omit != "qm":
        atoms.insert("qm", np.array([1, 1, 0, 0, 0], np.uint64))
    if omit != "charge":
        atoms.insert("charge", np.array(_CHARGES))
    frame["atoms"] = atoms
    return frame


def coupling(a=0.39, cutoff=6.0):
    term = atv.scf.QmmmPolarizable([], lj_cutoff=cutoff, embed_cutoff=cutoff)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    term.set_polarization(0.85, a)
    term.set_convergence(1e-12)
    term.set_max_iter(100)
    return term


def evaluate(term, reach=6.0):
    driver = atv.Evaluate(units="metal").set_evaluator(term)
    return driver.set_neighbor(atv.neighbor.NeighborList(reach, 0.3))


def vectors(frame, prefix):
    return np.column_stack([frame["atoms"][prefix + k] for k in "xyz"])


@pytest.mark.parametrize("a", [0.39, 0.0])
def test_evaluate_matches_stationary_solution_and_reactions(a):
    term = coupling(a)
    driver = evaluate(term)
    frame = molecule()
    for moved in (False, True):
        if moved:
            y = _XYZ[:, 1].copy()
            y[3] += 0.37
            frame["atoms"].insert("y", y)
        pin = _PINS[2 * int(moved) + int(a == 0)]
        term.set_polarization(0.85, a)
        driver.run(frame)
        assert 1 < term.last_pol_iters() <= 100
        assert term.last_mm_energy() == 0
        np.testing.assert_allclose([term.last_pol_energy(), frame.meta["energy"]], pin[:2], rtol=1e-8, atol=0)
        np.testing.assert_array_equal(frame["atoms"]["charge"], _CHARGES)
        mu = vectors(frame, "induced_dipole_")
        np.testing.assert_array_equal(mu[:2], 0)
        np.testing.assert_allclose(mu[2:].ravel(), pin[2:11], rtol=1e-8, atol=0)
        forces = vectors(frame, "f").ravel()
        np.testing.assert_allclose(forces, pin[26:], rtol=1e-8, atol=0)
        term.set_polarization(0)
        driver.run(frame)
        assert term.last_pol_iters() == term.last_pol_energy() == 0
        assert frame.meta["energy"] == term.last_qm_energy()
        np.testing.assert_array_equal(vectors(frame, "induced_dipole_"), 0)
        np.testing.assert_allclose(forces - vectors(frame, "f").ravel(), pin[11:26], rtol=1e-8, atol=0)


def test_evaluate_recovers_after_exhaustion():
    term = coupling()
    driver = evaluate(term)
    frame = molecule()
    driver.run(frame)
    term.set_max_iter(1)
    with pytest.raises(RuntimeError, match="did not converge after 1"):
        driver.run(frame)
    assert term.last_pol_energy() == term.last_pol_iters() == 0
    term.set_max_iter(100)
    driver.run(frame)
    np.testing.assert_allclose(frame.meta["energy"], _PINS[0, 1], rtol=1e-8, atol=0)


@pytest.mark.parametrize("omit", ["charge", "qm"])
def test_evaluate_requires_source_fields(omit):
    with pytest.raises(RuntimeError, match=r"charge|qm|Qm"):
        evaluate(coupling()).run(molecule(omit))


def test_evaluate_requires_neighbor_list():
    with pytest.raises(RuntimeError, match="no neighbor list was registered"):
        atv.Evaluate(units="metal").set_evaluator(coupling()).run(molecule())


def test_evaluate_induction_ignores_embedding_cutoff_and_excludes_skin():
    term = coupling(cutoff=1.0)
    frame = molecule()
    with pytest.raises(RuntimeError, match="increase the NeighborList cutoff"):
        evaluate(term, 4.2).run(frame)
    evaluate(term).run(frame)
    assert term.last_qm_energy() == 0
    np.testing.assert_allclose(frame.meta["energy"], _PINS[0, 0], rtol=1e-8, atol=0)


@pytest.mark.parametrize("method", ["RHF", "RKS"])
def test_evaluate_retains_electronic_engine_and_coupling(method):
    frame = molecule()
    frame["atoms"].insert("atomic_number", np.array([1, 1, 8, 8, 8], np.uint64))
    term = atv.scf.QmmmPolarizable([], 6, 6)
    term.set_evaluator(atv.scf.RHF("STO-3G") if method == "RHF" else atv.scf.RKS("STO-3G", "LSDA"))
    driver = evaluate(term)
    del term
    gc.collect()
    driver.run(frame)
    assert np.isfinite(frame.meta["energy"])
    assert np.linalg.norm(vectors(frame, "induced_dipole_")) > 0
    np.testing.assert_array_equal(frame["atoms"]["charge"], _CHARGES)


@pytest.mark.parametrize("right", [-2.0, 8.0])
def test_evaluate_uses_nearest_sources_and_open_tensor(right):
    # Unit nuclear source at zero. The two nearest fields are +/-1/4.
    # The antisymmetric axial mode has eigenvalue -2/r³ at the input separation r.
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(10.0)
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, 2.0, right]))
    atoms.insert("y", np.zeros(3))
    atoms.insert("z", np.zeros(3))
    atoms.insert("charge", np.zeros(3))
    atoms.insert("type_id", np.ones(3, np.uint64))
    atoms.insert("atomic_number", np.array([1, 8, 8], np.uint64))
    atoms.insert("qm", np.array([1, 0, 0], np.uint64))
    frame["atoms"] = atoms
    term = coupling(a=0)
    evaluate(term).run(frame)
    moment = 0.25 / (1 / term.alpha + 2 / abs(2 - right) ** 3)
    np.testing.assert_allclose(frame["atoms"]["induced_dipole_x"], [0, moment, -moment], rtol=1e-8, atol=0)


def test_evaluate_rejects_coincident_uncharged_mm_sites():
    frame = molecule()
    frame["atoms"].insert("charge", np.zeros(5))
    for axis, column in zip("xyz", _XYZ.T, strict=True):
        values = column.copy()
        values[3] = values[2]
        frame["atoms"].insert(axis, values)
    with pytest.raises(ValueError, match="positive finite source separations"):
        evaluate(coupling()).run(frame)


def test_evaluate_clears_moments_without_mm_sites():
    frame = molecule()
    frame["atoms"].insert("qm", np.ones(5, np.uint64))
    frame["atoms"].insert("charge", np.zeros(5))
    frame["atoms"].insert("induced_dipole_y", np.ones(5))
    term = coupling()
    evaluate(term).run(frame)
    np.testing.assert_array_equal(vectors(frame, "induced_dipole_"), 0)
    assert frame.meta["energy"] == term.last_pol_iters() == 0
