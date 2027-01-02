"""NDDO energies, charges and forces compared with AmberTools SQM."""

from __future__ import annotations

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _gfn_frame


# AmberTools 26.0 SQM 19, sqm -O -i sqm.in -o sqm.out. Singlet, qm_theory and
# qmcharge below, maxcyc=0, tight_p_conv=1, scfconv=1.d-10, itrmax=1000,
# verbosity=4, printcharges=1. Total SCF energy and heat of formation in eV,
# Mulliken charges rounded to 0.001 e. Negate "Forces on QM atoms" (gradients)
# and divide by 23.061 kcal/mol per eV to obtain forces in eV/Angstrom.
@pytest.mark.parametrize(
    "factory, charge, energy, heat, charges, forces",
    [
        (
            atv.semiempirical.MNDO,
            +1,
            -256.94719502,
            7.18140672,
            [0.061, 0.242, 0.246, 0.227, 0.223],
            [
                [-0.7969230085, -0.6667069165, 1.092608852],
                [-0.2719669478, -0.0634738813, -0.1267944294],
                [0.7928769539, 0.7310227584, -0.6261648955],
                [-0.267467452, 0.5430477658, -0.059381374],
                [0.5434804544, -0.5438897264, -0.2802681532],
            ],
        ),
        (
            atv.semiempirical.MNDO,
            -1,
            -787.08766869,
            -4.10877188,
            [0.342, -0.602, -0.663, -0.077],
            [
                [-3.1892000774, 2.869571333, 0.2894128966],
                [4.859644599, -1.5847551743, 0.0118329464],
                [-1.5194468001, -0.5712317054, -0.1776203261],
                [-0.1509977214, -0.7135844533, -0.1236255169],
            ],
        ),
        (
            atv.semiempirical.PM3,
            +1,
            -217.07838005,
            6.76597619,
            [0.929, 0.023, 0.027, 0.012, 0.009],
            [
                [-0.675947475, -0.5709585282, 0.8825519364],
                [-1.0236390625, -0.7917879867, -0.7596330723],
                [1.3844303558, 1.347754617, -1.2529867557],
                [0.4374406932, -0.1079446737, 0.6618548969],
                [-0.1222845114, 0.1229365717, 0.4682129948],
            ],
        ),
        (
            atv.semiempirical.PM3,
            -1,
            -722.48934262,
            -4.6666888,
            [0.388, -0.638, -0.701, -0.049],
            [
                [-2.597011792, 2.2195279192, 0.2663455833],
                [2.8416905024, -0.9243778358, -0.0252289786],
                [-0.3879568744, -1.1565325463, -0.1054323896],
                [0.1432781639, -0.1386175371, -0.1356842151],
            ],
        ),
    ],
)
def test_sqm_ion_results_in_metal_units(factory, charge, energy, heat, charges, forces):
    if charge == 1:
        frame = _gfn_frame(
            [7, 1, 1, 1, 1],
            np.array([[0, 0, 0], [0.62, 0.60, 0.56], [-0.59, -0.61, 0.63], [-0.62, 0.54, -0.59], [0.55, -0.58, -0.61]]),
        )
    else:
        frame = _gfn_frame(
            [6, 8, 8, 1], np.array([[0, 0, 0], [1.22, 0.08, 0.03], [-0.61, 1.12, -0.04], [-0.58, -0.94, 0.08]])
        )
    frame.meta["units_style"] = "metal"
    method = factory(charge=charge)
    method.set_convergence(1e-10, 1e-11)
    actual = method.calc_forces(frame)
    result = method.last_result()
    assert result.converged
    assert result.total_energy_ev == pytest.approx(energy, abs=0.001)
    assert method.last_heat_of_formation() == pytest.approx(heat, abs=0.001)
    assert sum(result.mulliken_charges) == pytest.approx(charge, abs=1e-8)
    np.testing.assert_allclose(result.mulliken_charges, charges, rtol=0, atol=0.0006)
    np.testing.assert_allclose(actual, forces, rtol=0, atol=0.002)
    np.testing.assert_allclose(result.forces_ev_a, np.ravel(forces), rtol=0, atol=0.002)


# ── Mulliken parity with AmberTools SQM on a 71-atom molecule ────────

#: SQM prints Mulliken charges to 1e-3 e, so rounding alone allows 5e-4 e;
#: up to another 5e-4 e covers its STO-6G overlap and legacy constants.
#: Observed maximum: 5.99e-4 e.
_TOL_SQM_CHARGE = 1.0e-3  # [e]
#: H-capped PBIX-Br repeat unit: atomic number, position [Å] and the Mulliken
#: charge of AmberTools 26.1 SQM (AM1, scfconv 1e-8, no optimization).
_SQM_MONOMER = [
    (6, 5.057146, -1.835262, 1.749825, -0.208),
    (6, 4.617435, -0.828290, 0.683967, -0.027),
    (6, 5.857493, -0.195827, 0.149660, -0.203),
    (6, 3.623556, 0.160145, 1.268840, -0.135),
    (6, 2.722541, 0.454252, 0.124461, 0.039),
    (6, 2.722970, -0.821815, -0.629536, -0.074),
    (6, 1.847291, -1.370100, -1.562579, -0.107),
    (6, 2.103990, -2.621721, -2.126998, -0.132),
    (6, 3.219713, -3.361004, -1.791256, -0.127),
    (6, 4.085909, -2.817219, -0.867394, -0.117),
    (6, 3.827099, -1.586837, -0.317000, -0.075),
    (6, 3.225853, 1.502641, -0.831550, -0.144),
    (6, 2.587776, 2.745811, -0.321831, -0.023),
    (6, 2.344869, 3.774199, -1.403861, -0.202),
    (6, 3.453085, 3.387446, 0.740201, -0.205),
    (6, 1.313661, 2.242678, 0.239693, -0.049),
    (6, 0.135757, 2.898555, 0.517450, -0.149),
    (6, -0.959581, 2.237642, 1.052004, 0.083),
    (8, -2.087837, 3.008063, 1.287454, -0.309),
    (6, -0.918745, 0.868460, 1.334993, -0.084),
    (6, -2.105499, 0.222160, 1.901014, -0.075),
    (6, -1.881085, -1.025483, 2.671668, 0.431),
    (9, -3.145645, -1.451009, 3.110210, -0.174),
    (9, -1.166738, -0.804692, 3.843940, -0.153),
    (9, -1.368407, -2.055128, 1.936848, -0.147),
    (6, -3.175679, 0.011229, 0.893806, -0.079),
    (6, -3.131531, -1.001686, -0.051520, -0.103),
    (6, -4.138933, -1.194651, -0.982841, -0.130),
    (6, -5.241398, -0.374857, -1.006792, -0.064),
    (6, -6.355824, -0.522724, -1.974328, -0.123),
    (6, -7.441234, -1.427483, -1.480363, -0.163),
    (6, -6.953261, -2.825141, -1.197378, -0.211),
    (35, -8.478489, -3.837584, -0.575575, -0.054),
    (6, -5.311376, 0.631819, -0.086675, -0.134),
    (6, -4.312606, 0.822804, 0.836518, -0.109),
    (6, 0.269108, 0.238566, 1.047997, -0.084),
    (6, 1.367581, 0.896562, 0.512997, -0.076),
    (1, 1.437082, -3.067559, -2.854341, 0.126),
    (1, 3.461213, -4.321497, -2.193564, 0.134),
    (1, -2.658087, 3.206892, 0.456578, 0.238),
    (1, -2.544430, 0.969419, 2.637489, 0.157),
    (1, 5.346795, -1.284274, 2.668272, 0.076),
    (1, 6.001885, -2.280854, 1.368621, 0.065),
    (1, 4.335477, -2.635735, 1.906826, 0.091),
    (1, 5.930303, -0.215861, -0.960830, 0.085),
    (1, 6.794985, -0.726408, 0.483557, 0.068),
    (1, 6.005054, 0.838088, 0.571123, 0.075),
    (1, 4.115575, 1.009645, 1.741547, 0.105),
    (1, 3.047016, -0.408607, 2.025206, 0.096),
    (1, 0.958291, -0.862117, -1.878137, 0.129),
    (1, 4.982346, -3.377260, -0.577571, 0.131),
    (1, 2.746492, 1.278455, -1.828933, 0.092),
    (1, 4.301395, 1.545192, -0.966648, 0.112),
    (1, 1.535483, 4.436362, -1.048689, 0.076),
    (1, 2.089568, 3.288683, -2.366738, 0.085),
    (1, 3.242298, 4.383778, -1.503138, 0.077),
    (1, 3.029818, 3.147015, 1.752790, 0.087),
    (1, 3.423835, 4.490125, 0.632229, 0.071),
    (1, 4.519111, 3.108195, 0.651345, 0.083),
    (1, 0.079676, 3.970936, 0.304374, 0.141),
    (1, -2.303257, -1.677496, -0.095385, 0.139),
    (1, -4.110528, -1.986513, -1.726267, 0.133),
    (1, -5.957880, -0.918137, -2.924391, 0.090),
    (1, -6.831303, 0.467499, -2.163004, 0.095),
    (1, -8.198600, -1.508145, -2.286560, 0.089),
    (1, -7.980418, -0.993923, -0.609278, 0.105),
    (1, -6.165657, -2.872183, -0.435351, 0.128),
    (1, -6.613174, -3.269460, -2.157774, 0.109),
    (1, -6.173653, 1.291960, -0.087211, 0.132),
    (1, -4.437718, 1.635061, 1.532541, 0.133),
    (1, 0.382042, -0.805796, 1.235246, 0.143),
]


def _sqm_monomer() -> tuple[molpy.Frame, np.ndarray]:
    table = np.array(_SQM_MONOMER)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, column in zip("xyz", table[:, 1:4].T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("atomic_number", table[:, 0].astype(np.uint32))
    frame["atoms"] = atoms
    return frame, table[:, 4]


class TestSqmMonomerParity:
    def test_mulliken_charges_match_sqm(self) -> None:
        frame, sqm_charges = _sqm_monomer()
        assert sqm_charges.shape == (71,)
        method = atv.semiempirical.AM1(charge=0)
        atv.single_point(frame, method)
        np.testing.assert_allclose(method.last_charges(), sqm_charges, rtol=0, atol=_TOL_SQM_CHARGE)
