"""Periodic GFN2-xTB at Gamma, tested through a molpy Frame.

tblite 0.8.0 Calculator("GFN2-xTB") with the geometry below in Bohr
(1 Å = 1.8897261245650618 Bohr), all axes periodic, charge=uhf=0,
temperature 0, accuracy 5e-5, max-iter 250, mixer-damping 0.4.
Result keys energy, charges, gradient and virial, with 27.211386245988 eV/Eh.
Forces are minus the gradient, stress is minus the virial per volume.
Each translated cell has its own Gamma point calculation.
"""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

_CELL = np.array([[5.31, 0.83, -0.47], [0, 5.68, 0.64], [0, 0, 6.11]])
_XYZ = np.array(
    [
        [1.31, 1.57, 1.84],
        [2.234, 1.729, 2.068],
        [0.958, 2.412, 1.531],
        [3.72, 3.91, 4.24],
        [4.518, 3.492, 4.589],
        [3.859, 4.841, 4.041],
    ]
)
_PINS = [
    (
        -275.9750384432799,
        [
            -0.560164689360412,
            0.28294049015680656,
            0.27723691384259497,
            -0.5648514531839139,
            0.2810366579719492,
            0.28380208057295986,
        ],
        [
            [0.09869176113815349, 0.09793330833470121, -0.018189975735855488],
            [-0.18713745543755708, 0.02559055839776621, -0.022331490128758204],
            [0.0924125840173542, -0.08575989852760973, 0.07771360559082245],
            [-0.22349192739321708, -0.3119586766603137, -0.006668323943183032],
            [-0.0868850647586683, 0.4720024252982635, -0.1739089714433781],
            [0.3064101024339328, -0.19780771684280718, 0.14338515566035165],
        ],
        [
            [-0.0016254567838933141, 0.0019772262687694207, -0.0010050891878627473],
            [0.001977226268769419, -0.002715519182568731, 0.001021159853421329],
            [-0.0010050891878627473, 0.001021159853421329, -0.0008255340914510191],
        ],
    ),
    (
        -551.9579411445164,
        [
            -0.5598590617025305,
            0.2826857767174755,
            0.27718061629199564,
            -0.564734272185428,
            0.28097901133305025,
            0.28374792955871797,
            -0.5598590097474683,
            0.28268580914968755,
            0.2771805318592191,
            -0.564734352067348,
            0.2809790848764271,
            0.2837479359161873,
        ],
        [
            [0.09011157362916662, 0.09688698871848123, -0.01971176707370596],
            [-0.1762696412603016, 0.028237372290887318, -0.02204631356914492],
            [0.09020727485627862, -0.08744352001148635, 0.07892159498367637],
            [-0.22894190251744093, -0.3103148599655295, -0.006761348929582029],
            [-0.08163476886265743, 0.4708917411829005, -0.1735865522303376],
            [0.3065270445703161, -0.1982576820582861, 0.1431843692075994],
            [0.0901111246115293, 0.09688662041379034, -0.019711731977954644],
            [-0.1762690942063215, 0.02823745881129649, -0.02204625807210137],
            [0.09020758771761707, -0.08744327308006394, 0.07892152265622276],
            [-0.22894194381531266, -0.31031474605970605, -0.006761321830574092],
            [-0.08163456552845055, 0.4708917196174228, -0.17358658909116673],
            [0.3065273108055771, -0.19825781985970714, 0.1431843959270686],
        ],
        [
            [-0.0019221713253176065, 0.00196476123102904, -0.0009799013195741797],
            [0.00196476123102904, -0.00272390589026261, 0.0010277880527211245],
            [-0.0009799013195741797, 0.0010277880527211265, -0.0008306091393442506],
        ],
    ),
]


def _water(n=1, units="electronic"):
    cell = _CELL @ np.diag([n, 1, 1])
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.tile(np.array([8, 1, 1], dtype=np.uint32), 2 * n))
    xyz = np.vstack([_XYZ + i * _CELL[:, 0] for i in range(n)])
    for key, col in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, col.copy())
        atoms.insert("f" + key, col.copy())
    frame["atoms"] = atoms
    return frame


def _method(tol=1e-9):
    method = atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice)
    method.set_max_iter(250)
    method.set_convergence(tol)
    return method


@pytest.mark.parametrize("n", [1, 2])
def test_calc_stress_triclinic(n):
    frame = _water(n)
    method = _method()
    energy, charges, forces, stress = _PINS[n - 1]
    previous = [frame["atoms"]["f" + key].copy() for key in "xyz"]
    tensor = np.asarray(method.calc_stress(frame))
    np.testing.assert_allclose(tensor[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]], stress, rtol=0, atol=1e-5)
    np.testing.assert_allclose(frame.meta["stress"], tensor * n * np.linalg.det(_CELL), rtol=0, atol=1e-12)
    assert frame.meta["energy"] == pytest.approx(energy, abs=1e-4, rel=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, rtol=0, atol=1e-4)
    for key, before in zip("xyz", previous, strict=True):
        np.testing.assert_array_equal(frame["atoms"]["f" + key], before)
    np.testing.assert_allclose(method.calc_forces(frame), forces, rtol=0, atol=1e-3)


@pytest.mark.parametrize("style, cutoff", [("metal", 27.0), ("nano", 2.7)])
def test_gfn2_mounted_lattice_uses_run_lengths(style, cutoff):
    # Evaluate converts this electronic Frame to driver units and back.
    frame = _water()
    driver = atv.Evaluate(units=style)
    driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.0)).set_evaluator(_method())
    driver.run(frame)
    energy, charges, forces, stress = _PINS[0]
    assert frame.meta["energy"] == pytest.approx(energy, abs=1e-4, rel=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, rtol=0, atol=1e-4)
    actual = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    np.testing.assert_allclose(actual, forces, rtol=0, atol=1e-3)
    tensor = np.asarray(frame.meta["stress"]) / np.linalg.det(_CELL)
    np.testing.assert_allclose(tensor[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]], stress, rtol=0, atol=1e-5)


def test_gfn2_mounted_lattice_rejects_short_cutoff_despite_skin():
    driver = atv.Evaluate(units="nano")
    driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3)).set_evaluator(_method())
    with pytest.raises(RuntimeError, match=r"cutoff|50 Bohr"):
        driver.run(_water())


def test_calc_stress_metal_pressure_in_bar():
    frame = _water(units="metal")
    stress = np.asarray(_method().calc_stress(frame))
    # 1 eV/Å³ = 1.602176634e6 bar (SI definition of the electron volt).
    np.testing.assert_allclose(
        stress / 1.602176634e6, np.asarray(frame.meta["stress"]) / np.linalg.det(_CELL), rtol=1e-7, atol=1e-12
    )


def test_calc_stress_failure_preserves_frame():
    frame = _water()
    method = _method()
    method.calc_stress(frame)
    energy = frame.meta["energy"]
    virial = np.array(frame.meta["stress"])
    charges = frame["atoms"]["charge"].copy()
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="SCC"):
        method.calc_stress(frame)
    assert frame.meta["energy"] == energy
    np.testing.assert_array_equal(frame.meta["stress"], virial)
    np.testing.assert_array_equal(frame["atoms"]["charge"], charges)


def test_calc_stress_requires_neutral_lattice():
    with pytest.raises(ValueError, match="lattice"):
        atv.semiempirical.GFN2().calc_stress(_water())
    with pytest.raises(ValueError, match="neutral"):
        atv.semiempirical.GFN2(charge=1, boundary=atv.semiempirical.DftbBoundary.lattice)
