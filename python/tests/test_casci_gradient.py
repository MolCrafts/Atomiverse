"""Analytic ground-state CASCI nuclear forces on canonical RHF orbitals."""

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import h2_frame, molpy

HARTREE = 27.211386245988
FORCE = HARTREE * 1.8897261245650618
WATER = [[0.05, 0.02, 0.11], [0.03, 0.80, -0.47], [-0.06, -0.72, -0.51]]

# PySCF 2.15.1, neutral singlets, Cartesian STO-3G, coordinates below in Å
# multiplied by 1.8897261245650618 for Bohr input. RHF thresholds 1e-12/1e-10,
# CASCI with canonicalization=False and one ground root, CI residual <=1e-10.
# mc.e_tot [Ha] and -Gradients(mc).kernel(mo_coeff=mf.mo_coeff, ci=mc.ci)
# [Ha/Bohr], CPHF requested 1e-12 (largest reported residual 1.38e-8).
PINS = [
    (
        [3, 1],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]],
        2,
        -7.8621288333716715,
        [[0.0, 0.0, 0.01700875956805553], [0.0, 0.0, -0.017008759568055087]],
    ),
    (
        [8, 1, 1],
        WATER,
        2,
        -74.96613910024534,
        [
            [0.0038624551505182514, -0.0005179179078079743, 0.03531083540612068],
            [-0.0012664918381083828, 0.011001335369020815, -0.017112548586414755],
            [-0.002595963312410743, -0.010483417461216504, -0.01819828681970037],
        ],
    ),
    (
        [8, 1, 1],
        WATER,
        4,
        -74.97282744832593,
        [
            [0.005337505874090431, -0.0010293848886705759, 0.04895612072709987],
            [-0.0017432391402153677, 0.015702925086045205, -0.023840547083610053],
            [-0.003594266733873863, -0.014673540197374768, -0.02511557364348782],
        ],
    ),
    (
        [1, 1],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        2,
        -1.1372838344885028,
        [[0.0, 0.0, 0.004554286543358432], [0.0, 0.0, -0.004554286543358543]],
    ),
]


@pytest.mark.parametrize("style,factor", [("electronic", 1.0), ("real", 23.060547830619)])
def test_calc_forces_recomputes_reference_and_publishes_correlated_total(style, factor):
    ref = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    ref.set_convergence(1e-12, residual=1e-10)
    if style == "real":
        # Exercise the direct SCF route without a resident Coulomb cache.
        ref.set_max_memory_mb(0.0)
    method = atv.scf.CASCI(ref)
    for numbers, xyz, active, energy, forces in PINS:
        frame = molpy.Frame()
        frame.meta["units_style"] = style
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
        for key, values in zip("xyz", np.array(xyz).T, strict=True):
            atoms.insert(key, values.copy())
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(20.0)
        result = method.calc_energy(frame, active, active)
        assert abs(result.e_casci - energy) <= 1e-8
        returned = method.calc_forces(frame, ncas=active, nelecas=active)
        published = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
        for key in ("energy", "energy_electronic"):
            assert abs(frame.meta[key] / (factor * HARTREE) - energy) <= 1e-8
        np.testing.assert_allclose(returned / FORCE, forces, atol=1e-6, rtol=0)
        np.testing.assert_allclose(published / (factor * FORCE), forces, atol=1e-6, rtol=0)


@pytest.mark.parametrize("x2c,electrons,reason", [(True, 2, "canonical"), (False, 1, "nelecas")])
def test_calc_forces_rejects_unsupported_input_without_publication(x2c, electrons, reason):
    frame = h2_frame()
    method = atv.scf.CASCI(atv.scf.RHF("STO-3G", x2c=x2c))
    with pytest.raises(ValueError, match=reason):
        method.calc_forces(frame, 2, electrons)
    assert frame.meta["energy"] == -314.15
    np.testing.assert_array_equal(frame["atoms"]["fz"], [0.5, 0.5])
