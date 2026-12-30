"""Closed-shell symmetry and constrained occupations in the public RHF API."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from test_hf_bindings import water_frame

skip_module_unless("ATV_BUILD_HF")

REFERENCE = Path(__file__).resolve().parents[2] / "tests/data/reference"


def ethene_frame():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([6, 6, 1, 1, 1, 1], dtype=np.uint32))
    atoms.insert("x", np.array([-0.669, 0.669, -1.232, -1.232, 1.232, 1.232]))
    atoms.insert("y", np.array([0.0, 0.0, 0.928, -0.928, 0.928, -0.928]))
    atoms.insert("z", np.zeros(6))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    return frame


# PySCF 2.15.1, neutral singlets in the indicated Cartesian frames (Å),
# 6-31G, exact RHF, MINAO, DIIS(8, start=1), conv_tol=1e-11,
# conv_tol_grad=1e-8, conv_check=False. kernel(), get_irrep_nelec(),
# label_orb_symm(). Tables in free then fixed order contain init_guess_by_1e()
# and, in population order, B (B.T S B)^-1 B.T S and Cocc Cocc.T S per irrep.
@pytest.mark.parametrize(
    "geometry,group,fixed,energy,pop,labels",
    [
        (
            water_frame,
            "C2v",
            {},
            -75.98397447272191,
            {"A1": 6, "B1": 2, "B2": 2},
            "A1 A1 B2 A1 B1 A1 B2 B2 B1 A1 A1 B2 A1",
        ),
        (
            water_frame,
            "C2v",
            {"B1": 0, "A1": 8},
            -75.17801691917452,
            {"A1": 8, "B1": 0, "B2": 2},
            "A1 A1 B2 A1 A1 B1 B2 A1 B1 B2 A1 B2 A1",
        ),
        (
            ethene_frame,
            "D2h",
            {},
            -78.00366449288258,
            {"Ag": 6, "B1g": 2, "B2g": 0, "B1u": 2, "B2u": 2, "B3u": 4},
            "Ag B3u Ag B3u B2u Ag B1g B1u B2g Ag B2u B3u B1g B3u Ag B1u B2u B2g Ag B3u B1g B2u Ag B3u B3u B1g",
        ),
        (
            ethene_frame,
            "D2h",
            {"B1u": 0, "B2g": 2},
            -77.48578025601391,
            {"Ag": 6, "B1g": 2, "B2g": 2, "B1u": 0, "B2u": 2, "B3u": 4},
            "Ag B3u Ag B3u B2u Ag B1g B2g B1u Ag B2u B3u B1g B3u Ag B2u B1u B2g Ag B3u B1g B2u Ag B3u B3u B1g",
        ),
    ],
)
def test_calc_energy_resolves_irreps(geometry, group, fixed, energy, pop, labels):
    frame = geometry()
    method = atv.scf.RHF("6-31G", tol=1e-11, max_iter=200)
    method.set_convergence(1e-11, residual=1e-8)
    method.set_symmetry(group, fixed)
    assert method.symmetry_group == group and method.irrep_electrons == fixed
    ref = np.load(REFERENCE / f"rhf_symmetry_{group}.npy")
    block = ref[len(ref) // 2 :] if fixed else ref[: len(ref) // 2]
    method.set_init_guess("hcore")
    # Compare in the unit-normalized contracted AO basis used by the reference.
    density, overlap = method.initial_density(frame, with_overlap=True)
    scale = np.sqrt(overlap.diagonal())
    np.testing.assert_allclose(density * scale[:, None] * scale[None, :], block[0], atol=1e-7, rtol=0)
    method.set_init_guess("minao")
    result = method.calc_energy(frame)
    assert result.converged and method.diis_error < 1e-8
    assert result.energy_ha == pytest.approx(energy, abs=1e-8, rel=0)
    assert method.irrep_populations == pop
    assert method.orbital_irreps == labels.split()
    for i, name in enumerate(pop):
        for occupied in (False, True):
            actual = method.irrep_projector(name, occupied_only=occupied)
            np.testing.assert_allclose(actual, block[1 + 2 * i + occupied], atol=1e-7, rtol=0)


@pytest.mark.parametrize("fixed", [{"A1": -2}, {"A1": 1}, {"A1": True}, {"A1": 2.0}, {"Ag": 0}])
def test_set_symmetry_rejects_invalid_counts(fixed):
    with pytest.raises((ValueError, TypeError)):
        atv.scf.RHF("6-31G").set_symmetry("C2v", fixed)


@pytest.mark.parametrize("fixed", [{"A2": 0}, {"B1": 6}, {"A1": 12}, {"A1": 0, "B1": 0}])
def test_initial_density_checks_capacity(fixed):
    h = atv.scf.RHF("6-31G")
    h.set_symmetry("C2v", fixed)
    with pytest.raises(ValueError, match="RHF"):
        h.initial_density(water_frame())


def test_clear_symmetry_and_failed_solve_invalidate_results():
    h = atv.scf.RHF("6-31G")
    with pytest.raises(ValueError, match="RHF"):
        h.set_symmetry("Td")
    h.set_symmetry("C2v")
    h.calc_energy(water_frame())
    saved = h.irrep_projector("B1")
    saved.fill(0)
    assert h.irrep_projector("B1").max() > 0.99
    with pytest.raises(ValueError, match="RHF"):
        h.irrep_projector("A2")
    frame = water_frame()
    frame["atoms"].insert("y", np.array([0.0, 0.7572, -0.49]))
    with pytest.raises(ValueError, match="RHF"):
        h.calc_energy(frame)
    with pytest.raises(RuntimeError):
        _ = h.orbital_irreps
    h.set_symmetry("C2v", {"B1": 0, "A1": 8})
    h.calc_energy(water_frame())
    assert h.irrep_populations["B1"] == 0
    h.clear_symmetry()
    assert h.symmetry_group is None and not h.irrep_electrons
    with pytest.raises(RuntimeError):
        _ = h.irrep_populations
    assert h.calc_energy(water_frame()).energy_ha == pytest.approx(-75.98397447272191, abs=1e-8, rel=0)


def test_initial_density_rejects_asymmetric_ghosts():
    h = atv.scf.RHF("6-31G", charge=1)
    h.set_symmetry("C2v")
    h.set_ghost_atoms([1])
    with pytest.raises(ValueError, match="RHF"):
        h.initial_density(water_frame())
