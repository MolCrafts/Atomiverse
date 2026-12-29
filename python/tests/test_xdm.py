"""Fixed-determinant molecular XDM(BJ) pins in atomic units.

Atomiverse b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7, regressions/scf/dispersion/molecular-xdm,
water, dimer and cluster. PySCF 2.15.1 PBE/STO-3G grid 3, 1e-12 Ha, 1e-10 gradient.
Each record contains n, Molden [Atoms] (Z, x, y, z in Bohr), occupied [MO] Ene
(Ha), then coefficient rows (AO, MO). Output from postg 1c227da0fa5490e44e3b2a5b0c9156d5aaf22cc5
BJ 0.754 1.102 case.molden pbe, in order of the printed lines
'moments and volumes' (M1², M2², M3², V), 'atomic polarizabilities' (alpha)
and Z minus 'hirshfeld charges' (population), interleaved per atom,
'coefficients and distances' (i, j, C6, C8, C10, Rvdw), 'dispersion energy' (Ha).
"""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _ANGSTROM_IN_BOHR, _make_frame

skip_module_unless("ATV_BUILD_HF")

# Match the archive's offset in Bohr, retaining the public Å convention.
_A2 = 1.102 / 0.52917720859 / _ANGSTROM_IN_BOHR


def test_constructor_parameters_are_read_only():
    model = atv.scf.XDM("STO-3G", a1=0.8, a2=1.25)
    assert (model.basis, model.a1, model.a2) == ("STO-3G", 0.8, 1.25)
    for name, value in (("basis", "6-31G"), ("a1", 0.6), ("a2", 2.0)):
        with pytest.raises(AttributeError):
            setattr(model, name, value)


def _decks():
    values = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/xdm_molecular.npy")
    # [GTO] normalized / raw first contraction coefficient, as in check.py:10-29.
    scale = [0.15432896872316 / 0.15432897, -0.099967228656673 / -0.09996723]
    scale += [0.15591626847816 / 0.15591627] * 3 + [0.15432897070298 / 0.15432897] * 2
    for copies in (1, 2, 3):
        n, nao, no = 3 * copies, 7 * copies, 5 * copies
        assert values[0] == n
        size = 1 + 4 * n + no + nao * no + 6 * n + 3 * n * (n + 1) + 1
        record, values = values[1:size], values[size:]
        geom, eps, coeff, atoms, pairs, energy = np.split(
            record, np.cumsum([4 * n, no, nao * no, 6 * n, 3 * n * (n + 1)])
        )
        z, x, y, zpos = geom.reshape(n, 4).T
        xyz = np.column_stack((x, y, zpos)) / _ANGSTROM_IN_BOHR
        frame = _make_frame(z.astype(int).tolist(), [15.999, 1.008, 1.008] * copies, xyz.tolist())
        c = coeff.reshape(nao, no) * np.array(scale * copies)[:, None]
        yield frame, c, eps, atoms.reshape(n, 6), pairs.reshape(-1, 6), energy.item()
    assert values.size == 0


@pytest.mark.parametrize("deck", list(_decks()), ids=["water", "dimer", "cluster"])
def test_calc_energy_and_diagnostics(deck):
    frame, c, eps, atoms, pairs, energy = deck
    model = atv.scf.XDM("STO-3G", 0.754, _A2)
    actual = model.calc_energy(frame, np.asfortranarray(c), eps)
    assert actual == pytest.approx(energy, abs=1e-10, rel=0)
    records = model.atoms
    observed = [[a.m1, a.m2, a.m3, a.volume, a.alpha, a.population] for a in records]
    np.testing.assert_allclose(observed, atoms, rtol=1e-7, atol=0)
    np.testing.assert_array_equal(pairs[:, :2], np.column_stack(np.triu_indices(len(atoms))) + 1)
    for row, col, c6, c8, c10, radius in pairs:
        i, j = int(row) - 1, int(col) - 1
        p, reverse = model.pair(i, j), model.pair(j, i)
        np.testing.assert_allclose([p.c6, p.c8, p.c10], [c6, c8, c10], rtol=1e-7, atol=0)
        assert p.radius == pytest.approx(radius, abs=5.01e-7, rel=0)
        assert (p.c6, p.c8, p.c10, p.radius) == (reverse.c6, reverse.c8, reverse.c10, reverse.radius)
    del model
    assert records[0].population == observed[0][-1]
    with pytest.raises(AttributeError):
        records[0].alpha = 0


def test_calc_energy_detects_wrong_damping():
    frame, c, eps, _, _, energy = next(_decks())
    model = atv.scf.XDM("STO-3G", 0.8, _A2)
    assert abs(model.calc_energy(frame, c, eps) - energy) > 1e-8


def test_calc_energy_rejects_invalid_orbitals_and_species():
    frame, c, eps, *_ = next(_decks())
    model = atv.scf.XDM("STO-3G", 0.754, _A2)
    with pytest.raises(ValueError, match="one orbital energy"):
        model.calc_energy(frame, c, eps[:-1])
    with pytest.raises(ValueError, match="finite orbital energies"):
        model.calc_energy(frame, c, eps * np.nan)
    with pytest.raises(ValueError, match="AO"):
        model.calc_energy(frame, c[:-1], eps)
    with pytest.raises(RuntimeError, match="Tr"):
        model.calc_energy(frame, 2 * c, eps)
    frame["atoms"]["atomic_number"] = np.array([6, 1, 1], dtype=np.uint32)
    with pytest.raises(ValueError, match="Z=6"):
        model.calc_energy(frame, c, eps)


def test_calc_energy_retains_rks_reference():
    frame, *_, energy = next(_decks())
    ks = atv.scf.RKS("STO-3G", "PBE", tol=1e-12)
    ks.calc_energy(frame)
    scf_energy = frame.meta["energy"]
    model = atv.scf.XDM(ks, 0.754, _A2)
    del ks
    assert (model.basis, model.a1, model.a2) == ("STO-3G", 0.754, _A2)
    assert model.calc_energy(frame) == pytest.approx(energy, abs=1e-10, rel=0)
    assert frame.meta["energy"] == scf_energy


def test_calc_energy_requires_matching_converged_reference():
    frame, *_ = next(_decks())
    model = atv.scf.XDM("STO-3G", 0.754, _A2)
    for mf in (atv.scf.RKS("6-31G", "PBE"), atv.scf.RKS("STO-3G", "PBE", charge=2)):
        with pytest.raises(ValueError, match="neutral STO-3G"):
            model.calc_energy(frame, mf)
    with pytest.raises(RuntimeError, match="converged"):
        model.calc_energy(frame, atv.scf.RKS("STO-3G", "PBE"))
    with pytest.raises(RuntimeError, match="converged"):
        atv.scf.XDM(atv.scf.RKS("STO-3G", "PBE"), 0.754, _A2).calc_energy(frame)
    with pytest.raises(ValueError, match="RKS reference"):
        model.calc_energy(frame)
