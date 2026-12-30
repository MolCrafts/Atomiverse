"""Fixed-geometry, neutral, closed-shell ALMO interaction energies."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(not extension_available() or not hasattr(_cpp, "RHF"), reason="requires ATV_BUILD_HF")

_H2 = [(1, 0.0, 0.0, 0.0), (1, 0.74, 0.0, 0.0)]
_WATER = [(8, 0.0, 0.0, 0.0), (1, 0.9572, 0.0, 0.0), (1, -0.239987, 0.927297, 0.0)]
_PARTNER = [(1, 0.25, 0.31, 2.11), (1, 0.25, 1.05, 2.11)]


def _frame(geometry, groups):
    z, x, y, zcoord = np.array(geometry).T
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30)
    atoms = molpy.Block()
    atoms.insert("atomic_number", z.astype(np.uint32))
    atoms.insert("mass", np.where(z == 8, 15.999, np.where(z == 2, 4.003, 1.008)))
    for name, column in zip("xyz", (x, y, zcoord), strict=True):
        atoms.insert(name, column.copy())
    if groups is not None:
        atoms.insert("group_mask", np.array(groups, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


# PySCF 2.15.1 RHF/STO-3G, singlets, coordinates above in Å times
# 1.8897261245650618 Bohr/Å, conv_tol=1e-11, conv_tol_grad=1e-12, conv_check=False.
# levels_Eh: monomer kernel sum, energy_tot(PA+PB) + Tr[PA K(PB)]/2,
# S-QR frozen, S-QR local minimum and dimer kernel. SciPy 1.18.1 least_squares
# zeroed the get_grad derivatives in C_X = O_X + V_X t_X (norm < 1e-11).
# A three-point Jacobian gave positive curvature. terms_Eh and interaction_Eh
# are the adjacent differences and the independent dimer-minus-monomers total.
@pytest.mark.parametrize(
    "a, levels, terms, interaction",
    [
        (
            _H2,
            (-2.23351861479285, -2.23477969623834, -2.2269949110587826, -2.2269961196431938, -2.2270687931410746),
            (-0.0012610814454898644, 0.007784785179557385, -1.2085844112164068e-06, -7.267349788087074e-05),
            0.006449821651775434,
        ),
        (
            _WATER,
            (-76.07973700118106, -76.08264613481755, -76.06996123037163, -76.07014292570652, -76.07139154614609),
            (-0.002909133636492811, 0.012684904445919187, -0.00018169533488787692, -0.0012486204395685263),
            0.008345455034969973,
        ),
    ],
)
def test_calc_energy(a, levels, terms, interaction):
    frame = _frame(a + _PARTNER, [1] * len(a) + [2, 2])
    frame.meta["energy"] = 42.0
    method = atv.scf.AlmoEDA("STO-3G")
    r = method.calc_energy(frame)
    assert isinstance(r, atv.scf.AlmoEDAResult)
    assert frame.meta["energy"] == 42.0
    assert 0 < r.iterations <= method.max_iter
    assert r.residual < method.tol
    actual = (r.e0, r.e_product, r.e_frozen, r.e_block, r.e_relaxed)
    parts = (r.electrostatic, r.pauli, r.polarization, r.charge_transfer)
    np.testing.assert_allclose(actual, levels, rtol=0, atol=1e-8)
    np.testing.assert_allclose(parts, terms, rtol=0, atol=1e-8)
    assert abs(r.interaction - interaction) < 1e-8
    assert abs(r.frozen_interaction - (levels[2] - levels[0])) < 1e-8
    assert abs(sum(parts) - r.interaction) <= 1e-10
    with pytest.raises(AttributeError):
        r.pauli = 0.0


def test_interleaved_fragments():
    atoms = _WATER + _PARTNER
    method = atv.scf.AlmoEDA("STO-3G")
    a = method.calc_energy(_frame(atoms, [1, 1, 1, 2, 2]))
    b = method.calc_energy(_frame([atoms[i] for i in [3, 1, 0, 4, 2]], [1, 2, 2, 1, 2]))
    for key in ("electrostatic", "pauli", "polarization", "charge_transfer", "interaction"):
        assert abs(getattr(a, key) - getattr(b, key)) < 1e-10


def test_no_virtuals():
    r = atv.scf.AlmoEDA("STO-3G").calc_energy(_frame([(2, 0, 0, 0), (2, 1.5, 0, 0)], [1, 2]))
    assert abs(r.polarization) < 1e-12
    assert abs(r.charge_transfer) < 1e-12


@pytest.mark.parametrize("groups", [None, [1, 3], [1, 1]])
def test_invalid_partition(groups):
    with pytest.raises(ValueError, match="group_mask"):
        atv.scf.AlmoEDA("STO-3G").calc_energy(_frame(_H2, groups))


def test_odd_electron_fragments():
    with pytest.raises(ValueError, match="even"):
        atv.scf.AlmoEDA("STO-3G").calc_energy(_frame(_H2, [1, 2]))


def test_iteration_limit():
    with pytest.raises(RuntimeError, match="converge"):
        atv.scf.AlmoEDA("STO-3G", max_iter=1).calc_energy(_frame(_H2 + _PARTNER, [1, 1, 2, 2]))
