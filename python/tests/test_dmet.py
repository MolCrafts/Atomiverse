"""One-shot interacting-bath energies through both public Frame entry points."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import has_domain

pytestmark = pytest.mark.skipif(not has_domain("hf"), reason="requires ATV_BUILD_HF")
EV = 27.211386245988
KCAL = EV * 1.602176634e-19 * 6.02214076e23 / 4184


def _frame(z, masks, number=1, bonds=()):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30)
    atoms = molpy.Block()
    n = len(z)
    atoms.insert("atomic_number", np.full(n, number, dtype=np.uint32))
    atoms.insert("mass", np.full(n, 1.008 if number == 1 else 4.003))
    atoms.insert("tag", np.arange(n, 0, -1, dtype=np.int32) * 7)
    atoms.insert("x", np.zeros(n))
    atoms.insert("y", np.zeros(n))
    atoms.insert("z", np.asarray(z) / 1.8897261245650618)
    if masks is not None:
        atoms.insert("group_mask", np.array(masks, dtype=np.uint64))
    frame["atoms"] = atoms
    if bonds:
        edges = molpy.Block()
        for label, column in zip(("atomi", "atomj"), zip(*bonds, strict=True), strict=True):
            edges.insert(label, np.array(column, dtype=np.uint32))
        edges.insert("type_id", np.ones(len(bonds), dtype=np.uint32))
        frame["bonds"] = edges
    return frame


def _check(result, total, shares, baths, cores):
    assert isinstance(result, atv.scf.DMETResult)
    assert result.e_tot == pytest.approx(total, abs=1e-8, rel=0)
    np.testing.assert_allclose(result.fragment_energies, shares, atol=1e-8, rtol=0)
    assert result.bath_counts == baths
    assert result.core_counts == cores
    assert 0 <= result.max_residual <= 1e-11


# Two electrons in the covalent and symmetric ionic singlets give the
# lower eigenvalue of [[0, -2t], [-2t, U]], shared equally by symmetry.
@pytest.mark.parametrize("t,u,root", [(1, 4, -0.8284271247461903), (0.7, 2, -0.7204650534085253), (1, 0, -2)])
def test_hubbard_dimer_repartition(t, u, root):
    solver = atv.scf.HubbardDMET(t, u)
    frame = _frame([0, 1], [8, 2], bonds=[(1, 0)])
    result = solver.calc_energy(frame)
    _check(result, root, [root / 2] * 2, [1, 1], [0, 0])
    assert result.fragment_ids == [2, 8]
    assert frame.meta["energy"] == pytest.approx(root * EV, abs=1e-8, rel=0)
    with pytest.raises(AttributeError):
        result.e_tot = 0
    frame["atoms"]["group_mask"][0] = 2
    frame.meta["units_style"] = "real"
    _check(solver.calc_energy(frame), root, [root], [0], [0])
    assert frame.meta["energy"] == pytest.approx(root * KCAL, abs=1e-8, rel=0)


@pytest.mark.parametrize("mask,bath,core", [([1, 1, 1, 2], [1, 1], [0, 1]), ([1, 1, 2, 2], [0, 0], [1, 1])])
def test_disconnected_dimers(mask, bath, core):
    frame = _frame(range(4), mask, bonds=[(0, 1), (3, 2)])
    result = atv.scf.HubbardDMET(1, 4).calc_energy(frame)
    root = 2 - 2 * np.sqrt(2)
    _check(result, 2 * root, [mask.count(i) * root / 2 for i in (1, 2)], bath, core)


# PySCF 2.15.1 direct_spin1.FCI, neutral singlets, STO-3G on the z axis
# (Bohr), symmetric Lowdin AOs, tol=1e-13. Total = kernel + energy_nuc.
# Electronic rows = sum_q h_pq gamma_qp + 1/2 sum_qrs (pq|rs) Gamma_pqrs
# from make_rdm12. Full baths span the FCI space. He2 is completely filled.
@pytest.mark.parametrize(
    "number,z,mask,total,rows,bath,core",
    [
        (1, [0, 1.4], [1, 2], -1.137275943617042, [-0.9257808289513791, -0.9257808289513784], 1, 0),
        (
            1,
            [0, 1.4, 3.2, 4.8],
            [8, 2, 8, 2],
            -2.2057519649497204,
            [-1.1709519939061535, -1.3333418653587557, -1.2861781243352928, -1.1250722315829402],
            2,
            0,
        ),
        (2, [0, 2.8], [1, 2], -5.594307135822689, [-3.511439282197059, -3.5114392821970575], 0, 1),
    ],
)
@pytest.mark.parametrize("memory_mb", [0, 4000])
def test_molecular_fci_limit(number, z, mask, total, rows, bath, core, memory_mb):
    frame = _frame(z, mask, number)
    rhf = atv.scf.RHF("STO-3G", tol=1e-12)
    rhf.set_max_memory_mb(memory_mb)
    solver = atv.scf.DMET(rhf)
    result = solver.calc_energy(frame)
    ids = sorted(set(mask))
    assert result.fragment_ids == ids
    shares = [sum(row for row, bit in zip(rows, mask, strict=True) if bit == group) for group in ids]
    _check(result, total, shares, [bath] * 2, [core] * 2)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * EV, abs=1e-10, rel=0)
    frame["atoms"]["group_mask"][:] = 1
    frame.meta["units_style"] = "real"
    whole = solver.calc_energy(frame)
    _check(whole, total, [sum(rows)], [0], [0])
    assert frame.meta["energy"] == pytest.approx(whole.e_tot * KCAL, abs=1e-8, rel=0)


@pytest.mark.parametrize("mask", [None, [0, 1], [1, 3]])
def test_invalid_partition_preserves_energy(mask):
    frame = _frame([0, 1.4], mask)
    frame.meta["energy"] = 17.0
    with pytest.raises(ValueError, match="group_mask"):
        atv.scf.DMET(atv.scf.RHF("STO-3G")).calc_energy(frame)
    assert frame.meta["energy"] == 17.0


@pytest.mark.parametrize("edges", [[], [(0, 0)], [(0, 1), (1, 0)], [(0, 1), (1, 2), (2, 3), (3, 0)]])
def test_invalid_graph(edges):
    with pytest.raises(ValueError, match="HubbardDMET"):
        atv.scf.HubbardDMET(1, 4).calc_energy(_frame(range(4), [1, 1, 2, 2], bonds=edges))


@pytest.mark.parametrize("t,u", [(0, 1), (np.inf, 1), (1, np.nan)])
def test_invalid_parameters(t, u):
    with pytest.raises(ValueError, match="finite"):
        atv.scf.HubbardDMET(t, u)


def test_interacting_chain_with_core_and_bath():
    # Half-filled four-site open chain at t=1. The occupied projector
    # (I - sign(h))/2 gives bath weights 4/5 and 1/5 on the opposite
    # sublattice. The projected hopping magnitude is |h|_ii = (h²+I)_ii/sqrt(5).
    # Bath double occupancy costs 17U/25 plus twice the core field 4U/25.
    # Thus both ionic states cost U, and the covalent singlet costs 4U/25.
    # Half the hopping energy plus U times the site double occupancy gives E_i.
    frame = _frame(range(4), [1, 2, 4, 8], bonds=[(0, 1), (1, 2), (2, 3)])
    u = 4
    d = np.array([2, 3, 3, 2]) / np.sqrt(5)
    gap = np.hypot(21 * u / 25, 4 * d)
    ionic = (1 - 21 * u / (25 * gap)) / 2
    shares = -4 * d**2 / gap + u * ionic / 2
    result = atv.scf.HubbardDMET(1, u).calc_energy(frame)
    _check(result, shares.sum(), shares, [1] * 4, [1] * 4)
