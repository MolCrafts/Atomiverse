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


# PySCF 2.15.1, Cartesian 6-31G, neutral singlets in Bohr. RHF 1e guess,
# DIIS(8) from 1, 1e-12 Ha / 1e-10 gradient, zero shift and damping.
# All-electron CCSD DIIS(8) 1e-12 Ha / 1e-10 norm, ccsd_t_lambda 1e-10.
# m.e_tot + m.ccsd_t(), m.ccsd_t(), -grad.ccsd_t.Gradients(m).kernel()
@pytest.mark.parametrize(
    "numbers,bohr,energy,increment,forces,style,scale",
    [
        (
            [8, 1, 1],
            [[0, 0, 0], [1.49, 0.18, 1.10], [-1.32, -0.31, 1.37]],
            -76.11789559026083,
            -0.0011700106697602154,
            [
                [-0.017196026986516566, -0.005536197583652563, 0.041173488906358635],
                [0.011259241084929705, 0.002666918325469947, -0.012039303276236701],
                [0.005936785901588859, 0.0028692792581827553, -0.029134185630121934],
            ],
            "electronic",
            1.0,
        ),
        (
            [1, 9],
            [[0, 0, 0], [0.36, -0.48, 1.80]],
            -100.11382918590729,
            -0.0007709083915147632,
            [
                [0.00826152341710823, -0.011015364556144491, 0.04130761708554109],
                [-0.008261523417107897, 0.011015364556144935, -0.041307617085545534],
            ],
            "real",
            23.060547830619,
        ),
    ],
)
def test_corrected_forces(numbers, bohr, energy, increment, forces, style, scale):
    frame = molecule(numbers, bohr, style)
    mf = atv.scf.RHF("6-31G", tol=1e-12, max_iter=200)
    mf.set_init_guess("hcore")
    mf.set_convergence(1e-12, residual=1e-10)
    mf.set_diis(8, start=1)
    mf.set_damping(0.0)
    method = atv.scf.CCSD(mf)
    method.set_convergence(1e-10)
    result = method.calc_forces(frame, triples=True)
    assert result.shape == (len(numbers), 3)
    assert abs(frame.meta["energy"] / (scale * EV) - energy) < 1e-8
    published = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    for f in (result, published / scale):
        np.testing.assert_allclose(f / (EV * BOHR_PER_ANGSTROM), forces, atol=1e-6, rtol=0)
    independent = method.ccsd_t(molecule(numbers, bohr))
    assert abs(independent.e_tot - energy) < 1e-8
    assert abs(independent.e_t - increment) < 1e-8
    assert abs(independent.e_t) > 1e-8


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
