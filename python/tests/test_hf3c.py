"""HF-3c single-point energies and Frame updates for isolated molecules."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")

# Psi4 v1.9.1 archive, tests/gcp/hf3c/{input.dat,output.ref}, PK RHF/MINIX
# (1.1rc3.dev5 3fbd859), DFTD3 3.1 rev 1, gCP 2.01. AB, A, B in that order.
# S22.py in psi4/share/psi4/databases, S22-4 and S22-8 in Angstrom. Each
# fragment occupies half the rows. No counterpoise ghosts or relaxation.
# HF lines 840,1032,1224 and 1899,2084,2269. Thresholds lines 738-9,1804-5.
# D3 lines 222,313,398 and 1330,1409,1483. BSSE [kcal/mol] followed by
# combined Egcp [Eh] lines 475-491,567-577,647-657,1556-70,1644-53,1722-31.
FORMAMIDE = (
    [
        (6, -2.018649, 0.052883, 0.000000),
        (8, -1.452200, 1.143634, 0.000000),
        (7, -1.407770, -1.142484, 0.000000),
        (1, -1.964596, -1.977036, 0.000000),
        (1, -0.387244, -1.207782, 0.000000),
        (1, -3.117061, -0.013701, 0.000000),
        (6, 2.018649, -0.052883, 0.000000),
        (8, 1.452200, -1.143634, 0.000000),
        (7, 1.407770, 1.142484, 0.000000),
        (1, 1.964596, 1.977036, 0.000000),
        (1, 0.387244, 1.207782, 0.000000),
        (1, 3.117061, 0.013701, 0.000000),
    ],
    [
        (
            -335.49351813100782,
            -0.03764557,
            -0.0982731065,
            [7.1525, 5.5244, 13.2716, 0.5692, 0.6507, 0.3863, 7.1525, 5.5244, 13.2716, 0.5692, 0.6507, 0.3863],
        ),
        (-167.73526323392852, -0.01536057, -0.0517644699, [7.0336, 3.9300, 13.0265, 0.5663, 0.5328, 0.3851]),
        (-167.73526323392852, -0.01536057, -0.0517644699, [7.0336, 3.9300, 13.0265, 0.5663, 0.5328, 0.3851]),
    ],
)
METHANE = (
    [
        (6, 0.000000, -0.000140, 1.859161),
        (1, -0.888551, 0.513060, 1.494685),
        (1, 0.888551, 0.513060, 1.494685),
        (1, 0.000000, -1.026339, 1.494868),
        (1, 0.000000, 0.000089, 2.948284),
        (6, 0.000000, 0.000140, -1.859161),
        (1, 0.000000, -0.000089, -2.948284),
        (1, -0.888551, -0.513060, -1.494685),
        (1, 0.888551, -0.513060, -1.494685),
        (1, 0.000000, 1.026339, -1.494868),
    ],
    [
        (
            -79.87449810960317,
            -0.01798501,
            0.0122408821,
            [13.3172, 0.6020, 0.6020, 0.6019, 0.5905, 13.3172, 0.5905, 0.6020, 0.6020, 0.6019],
        ),
        (-39.93743312432282, -0.00823635, 0.0060016797, [13.2746, 0.5913, 0.5913, 0.5911, 0.5901]),
        (-39.93743312432284, -0.00823635, 0.0060016797, [13.2746, 0.5901, 0.5913, 0.5913, 0.5911]),
    ],
)


def _frame(rows):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    numbers, *coordinates = zip(*rows, strict=True)
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    masses = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 53: 126.90}
    atoms.insert("mass", np.array([masses[z] for z in numbers]))
    for key, column in zip("xyz", coordinates, strict=True):
        atoms.insert(key, np.array(column, dtype=np.float64))
    frame["atoms"] = atoms
    return frame


@pytest.mark.parametrize("case", [FORMAMIDE, METHANE], ids=["S22-4", "S22-8"])
def test_calc_energy_frozen_binding(case):
    rows, references = case
    mid = len(rows) // 2
    model = atv.scf.HF3c(tol=1e-12)
    binding = np.zeros(4)
    expected = np.zeros(4)
    # Half a unit in the last printed place for each dispersion and
    # combined energy. The reference SCF energy stopping threshold is 1e-6.
    tolerance = np.array([1e-6, 5e-9, 0.0, 0.0])
    accumulated = np.zeros(4)
    for sign, geometry, (hf, d3, combined, bsse) in zip(
        (1, -1, -1), (rows, rows[:mid], rows[mid:]), references, strict=True
    ):
        frame = _frame(geometry)
        result = model.calc_energy(frame)
        assert isinstance(result, atv.scf.HF3cResult)
        assert result.converged and result.iterations > 0
        observed = np.array([result.e_hf, result.e_d3, result.e_gcp, result.e_srb])
        assert result.e_tot == result.energy_ha == sum(observed)
        assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-10)
        assert frame.meta["energy_electronic"] == frame.meta["energy"]
        assert len(bsse) == len(geometry)
        gcp = sum(bsse) / 627.5099
        tolerance[2] = len(bsse) * 0.00005 / 627.5099
        tolerance[3] = tolerance[2] + 5e-11
        target = np.array([hf, d3, gcp, combined - gcp])
        assert np.all(np.abs(observed - target) <= tolerance), observed - target
        assert result.e_gcp + result.e_srb == pytest.approx(combined, abs=5e-11)
        binding += sign * observed
        expected += sign * target
        accumulated += tolerance
        with pytest.raises(AttributeError):
            result.e_tot = 0.0
    assert np.all(np.abs(binding - expected) <= accumulated)
    if case is METHANE:
        # NoCP table, output.ref:2938, kcal/mol. Three frozen-leg errors.
        assert sum(binding) * 627.5099 == pytest.approx(-0.568930394730, abs=3 * (1e-6 + 5e-9 + 5e-11) * 627.5099)


def test_calc_energy_acetylene_xyz_precision():
    # S22-16 B, C C H H along z (Å). Psi4 archive above, output.ref:4476-4479.
    # The legacy XYZ reader truncates each signed coordinate toward zero at
    # ten decimal places (gCP 2.02 READAA). With the printed geometry, -level
    # hf3c -grad reproduces both gCP 2.01 Egcp:4050 and gradients:4058-4061.
    model = atv.scf.HF3c(tol=1e-12)
    archived = (0.6037268758, -0.6035361241, -1.6694241241, 1.6671528758)
    original = (2.900503, 1.693240, 0.627352, 3.963929)
    centered = (0.603726875869, -0.603536124131, -1.669424124131, 1.667152875869)
    # gCP 2.02 -level hf3c -grad on the original S22.py coordinates gives
    # Egcp = -0.0146802398 Eh. A full-precision translation preserves it.
    for positions, expected in ((archived, -0.0146802399), (original, -0.0146802398), (centered, -0.0146802398)):
        frame = _frame([(z, 0, 0, r) for z, r in zip((6, 6, 1, 1), positions, strict=True)])
        result = model.calc_energy(frame)
        assert result.e_gcp + result.e_srb == pytest.approx(expected, abs=5e-11)


def test_calc_energy_iodine_pair():
    # Neutral singlet I2 at 2.666 Å. PySCF 2.15.1 RHF total, conv_tol=1e-9,
    # 1.8897261245650618 Bohr/Å. Iodine MINIX is spherical def2-SVP with
    # def2-ECP (50 electrons, 52 orbitals). Half a printed unit for each
    # correction in Hartree, DFTD3 3.1 Rev 1 -func hf3c -bj (Edisp) and
    # gCP 2.02 -level hf/minix (Egcp, I mapped to Br). -level hf3c adds no SRB.
    frame = _frame([(53, 0, 0, 0), (53, 0, 0, 2.666)])
    result = atv.scf.HF3c(tol=1e-9).calc_energy(frame)
    assert result.e_hf == pytest.approx(-593.3161818794347, abs=1e-9)
    assert result.e_d3 == pytest.approx(-0.00799171, abs=5e-9)
    assert result.e_gcp == pytest.approx(0.0001588509, abs=5e-11)
    assert result.e_srb == 0.0


def test_calc_energy_unrestricted_hydrogen():
    model = atv.scf.HF3c(occupations=(1, 0))
    result = model.calc_energy(_frame([(1, 0, 0, 0)]))
    assert tuple(model.occupations) == (1, 0)
    assert result.e_d3 == result.e_gcp == result.e_srb == 0
    assert -0.5 < result.e_tot < 0  # variational bound for atomic hydrogen
    assert atv.scf.RHF("MINIX").basis == "MINIX"


@pytest.mark.parametrize("option", ["basis", "ri", "ghost_atoms", "xc", "dispersion", "periodic", "srb", "gcp"])
def test_fixed_hamiltonian(option):
    with pytest.raises(TypeError):
        atv.scf.HF3c(**{option: True})
    model = atv.scf.HF3c()
    assert not hasattr(model, "set_" + option)
    with pytest.raises(AttributeError):
        setattr(model, option, True)


def test_calc_energy_updates_both_energies_only_on_success():
    frame = _frame(METHANE[0][:5])
    frame.meta["energy"] = 42.0
    frame.meta["energy_electronic"] = -11.0
    with pytest.raises(RuntimeError, match="converge"):
        atv.scf.HF3c(max_iter=1).calc_energy(frame)
    assert frame.meta["energy"] == 42.0
    assert frame.meta["energy_electronic"] == -11.0
    with pytest.raises(ValueError, match="occupation"):
        atv.scf.HF3c(occupations=(1, 1)).calc_energy(frame)
    assert frame.meta["energy"] == 42.0
    assert frame.meta["energy_electronic"] == -11.0
    result = atv.scf.HF3c().calc_energy(frame)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-10)
    assert frame.meta["energy_electronic"] == frame.meta["energy"]
