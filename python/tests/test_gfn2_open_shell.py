"""Integer occupations in molecular GFN2 at zero temperature."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv


def _frame(numbers, xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for key, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    return frame


# xtb 6.8.0 (103e542) mol.xyz --gfn 2 --chrg 0 --uhf M-1 --etemp 0 --grad
# --acc 0.0001 --iterations 500 --norestart --json. Coordinates in Å.
# energy (second line) × 27.211386245988 eV/Eh, charges in e, and the
# negative gradient × 27.211386245988 × 1.8897261245650618 in eV/Å.
@pytest.mark.parametrize(
    "numbers,xyz,multiplicity,energy,charges,forces",
    [
        pytest.param(
            [6, 1, 1, 1],
            [[0, 0, 0], [1.09, 0.03, 0.02], [-0.56, 0.94, -0.04], [-0.51, -0.96, 0.05]],
            2,
            -96.9223660704571,
            [-0.14676193, 0.04781108, 0.04889986, 0.05005099],
            [
                [0.066995096629, 0.175974894917, 0.030212881196],
                [-0.761705362425, -0.022410730316, -0.019747474931],
                [0.413375107241, -0.834993196470, 0.030299262673],
                [0.281335158556, 0.681429031869, -0.040764668938],
            ],
            id="methyl-doublet",
        ),
        pytest.param(
            [8, 8],
            [[0, 0, 0], [1.31, 0.19, 0.14]],
            3,
            -214.63331455498925,
            [0, 0],
            [[6.428897294735, 0.932435485496, 0.687057726155], [-6.428897294735, -0.932435485496, -0.687057726155]],
            id="oxygen-triplet",
        ),
    ],
)
def test_gfn2_open_shell(numbers, xyz, multiplicity, energy, charges, forces):
    method = atv.semiempirical.GFN2(charge=0, multiplicity=multiplicity)
    method.set_convergence(2e-9)
    method.set_max_iter(500)
    frame = _frame(numbers, xyz)
    np.testing.assert_allclose(method.calc_forces(frame), forces, atol=1e-3, rtol=0)
    published = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    np.testing.assert_allclose(published, forces, atol=1e-3, rtol=0)
    assert frame.meta["energy"] == pytest.approx(energy, abs=1e-4, rel=0)
    assert method.last_energy() == frame.meta["energy"]
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-4, rtol=0)
    np.testing.assert_allclose(method.last_charges(), charges, atol=1e-4, rtol=0)
    assert method.last_scc_residual() <= method.tol
    fresh = _frame(numbers, xyz)
    result = method.calc_energy(fresh)
    assert result.converged
    assert result.energy_ha * 27.211386245988 == pytest.approx(energy, abs=1e-4, rel=0)
    assert fresh.meta["energy"] == pytest.approx(energy, abs=1e-4, rel=0)
    np.testing.assert_allclose(fresh["atoms"]["charge"], charges, atol=1e-4, rtol=0)


def test_gfn2_multiplicity_is_read_only():
    assert atv.semiempirical.GFN2().multiplicity == 1
    method = atv.semiempirical.GFN2(charge=1, multiplicity=2)
    assert method.multiplicity == 2 and method.charge == 1
    with pytest.raises(AttributeError):
        method.multiplicity = 3
    with pytest.raises(ValueError, match="multiplicity"):
        atv.semiempirical.GFN2(multiplicity=0)


@pytest.mark.parametrize("charge,multiplicity", [(0, 2), (1, 3)])
def test_gfn2_inconsistent_parity(charge, multiplicity):
    frame = _frame([8, 8], [[0, 0, 0], [1.31, 0.19, 0.14]])
    with pytest.raises(ValueError, match="multiplicity"):
        atv.semiempirical.GFN2(charge, multiplicity).calc_energy(frame)


def test_gfn2_no_paired_orbitals():
    # H2+ has one electron. Inversion symmetry requires equal charges.
    frame = _frame([1, 1], [[0, 0, 0], [1.06, 0, 0]])
    method = atv.semiempirical.GFN2(charge=1, multiplicity=2)
    forces = method.calc_forces(frame)
    np.testing.assert_allclose(method.last_charges(), [0.5, 0.5], atol=1e-10, rtol=0)
    np.testing.assert_allclose(forces[0], -forces[1], atol=1e-10, rtol=0)


def test_gfn2_spin_scale():
    assert atv.semiempirical.GFN2().spin_scale == 0.0
    method = atv.semiempirical.GFN2(multiplicity=3, spin_scale=1.0)
    assert method.spin_scale == 1.0
    with pytest.raises(AttributeError):
        method.spin_scale = 0.5
    with pytest.raises(ValueError, match="spin_scale"):
        atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice, spin_scale=1.0)
    frame = _frame([8, 8], [[0, 0, 0], [1.31, 0.19, 0.14]])
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    # GFN2.CalcForcesMatchesSpinPolarizedMolecules pins this energy in eV.
    assert frame.meta["energy"] == pytest.approx(-215.3911930026614, abs=1e-4, rel=0)
