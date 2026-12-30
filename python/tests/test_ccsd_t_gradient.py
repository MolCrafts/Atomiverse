"""Restricted CCSD(T) forces and corrected energy at the public Frame boundary."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from test_hf_bindings import h2_frame, water_frame

EV = 27.211386245988
BOHR_PER_ANGSTROM = 1.8897261245650618


def molecule(numbers, bohr, style="electronic"):
    frame = molpy.Frame()
    frame.meta["units_style"] = style
    frame.meta["energy"] = -12.0
    block = molpy.Block()
    block.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for axis, values in zip("xyz", np.array(bohr).T, strict=True):
        block.insert(axis, values / BOHR_PER_ANGSTROM)
        block.insert("f" + axis, np.full(len(numbers), 72.0))
    frame["atoms"] = block
    frame.box = molpy.Box.cube(40.0)
    return frame


def test_corrected_forces():
    # Hydrogen fluoride with the C++ CcsdTGradient pin. The result uses eV/Å
    # while the frame stores kcal/mol and kcal/(mol Å).
    frame = molecule([1, 9], [[0, 0, 0], [0.36, -0.48, 1.80]], "real")
    scale = 23.060547830619
    mf = atv.scf.RHF("6-31G", tol=1e-12, max_iter=200)
    mf.set_init_guess("hcore")
    mf.set_convergence(1e-12, residual=1e-10)
    mf.set_diis(8, start=1)
    mf.set_damping(0.0)
    method = atv.scf.CCSD(mf)
    method.set_convergence(1e-10)
    result = method.calc_forces(frame, triples=True)
    assert result.shape == (2, 3)
    assert abs(frame.meta["energy"] / (scale * EV) + 100.11382918590729) < 1e-8
    assert abs(result[0, 2] / (EV * BOHR_PER_ANGSTROM) - 0.04130761708554109) < 1e-6
    published = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(published / scale, result, atol=1e-12, rtol=0)


def test_triples_zero_virtuals():
    # One isolated He atom in STO-3G has no virtuals and exact translational invariance.
    frame = molecule([2], [[0, 0, 0]])
    method = atv.scf.CCSD(atv.scf.RHF("STO-3G"))
    np.testing.assert_allclose(method.calc_forces(frame, triples=True), [[0, 0, 0]], atol=1e-12, rtol=0)


def test_triples_failure_preserves_frame():
    frame = h2_frame()
    mf = atv.scf.RHF("STO-3G")
    method = atv.scf.CCSD(mf)
    method.set_max_iter(1)
    with pytest.raises(ValueError, match="amplitudes did not converge"):
        method.calc_forces(frame, triples=True)
    assert frame.meta["energy"] == -314.15
    np.testing.assert_array_equal(frame["atoms"]["fx"], [0.125, 0.125])


def test_triples_requires_canonical_all_electron_reference():
    frame = water_frame()
    mf = atv.scf.RHF("STO-3G")
    method = atv.scf.CCSD(mf)
    method.set_frozen(1)
    with pytest.raises(ValueError, match="frozen"):
        method.calc_forces(frame, triples=True)
    method.set_frozen(0)
    mf.set_level_shift(0.3)
    with pytest.raises(ValueError, match="canonical"):
        method.calc_forces(frame, triples=True)
    with pytest.raises(TypeError):
        method.calc_forces(frame, True)
