"""DFTB+ 26.1, 3ob-3-1. Neutral formamide at Gamma in two independent skew cells.

Geometry below in Å times 1.8897261245650618 for the input in Bohr. Atomic
SCC, H(s) and C/N/O(sp), 0 K, 1e-11 e, 300 steps, EwaldTolerance 1e-12.
ThirdOrder and ThirdOrderFull off, HCorrection None, no dispersion.
results.tag extrapolated0_energy, gross_atomic_charges, forces and stress
converted with 27.211386245988 eV/Ha. Energy SCC is from detailed.out [Ha].
"""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

PINS = {
    1: (
        -232.605654504477,
        0.0278457962,
        [0.472650361749, -0.5491170198299, -0.3843549566521, 0.0051522569141, 0.2256297179544, 0.2300396398644],
        [
            [0.6919125055512, 1.3729690633348, 0.3790551975233],
            [2.1899783140778, -0.8090491093749, -0.0344968153922],
            [-1.8971575183067, -0.2712924128835, -0.2152915357173],
            [-1.1053480995035, -1.3625070366329, -0.2345276010962],
            [0.1842920941962, 0.5544328680178, -0.2459324058326],
            [-0.063677296015, 0.5154466275386, 0.3511931605149],
        ],
        [
            0.0352949159028,
            -0.0097655539574,
            -0.0026336924751,
            -0.0097655538659,
            0.0098433303901,
            0.001180965212,
            -0.0026336925049,
            0.0011809649442,
            0.0035925705591,
        ],
    ),
    2: (
        -465.2597885844777,
        0.0556250151,
        [
            0.4716825829568,
            -0.5485371046879,
            -0.3844063497055,
            0.0063429628063,
            0.2257798544888,
            0.2291380541414,
            0.4716825829568,
            -0.5485371046878,
            -0.3844063497055,
            0.0063429628063,
            0.2257798544889,
            0.2291380541415,
        ],
        [
            [0.6000810496827, 1.429176207215, 0.3670251048902],
            [2.3148172916552, -0.7295787327192, -0.011036891407],
            [-1.8414531477901, -0.3646221934401, -0.2045201510032],
            [-1.0904815463152, -1.34843762249, -0.238728908549],
            [0.1693574022977, 0.5484189893446, -0.2491533037504],
            [-0.1523210495304, 0.4650433520897, 0.3364141498195],
            [0.6000810497086, 1.4291762072329, 0.3670251049098],
            [2.3148172916515, -0.7295787327289, -0.0110368914166],
            [-1.8414531477874, -0.364622193436, -0.2045201510106],
            [-1.0904815463218, -1.3484376224733, -0.2387289085491],
            [0.1693574022956, 0.5484189893446, -0.2491533037504],
            [-0.1523210495465, 0.4650433520608, 0.3364141498168],
        ],
        [
            0.0362254066439,
            -0.0103888194548,
            -0.0025459158435,
            -0.0103888193941,
            0.0081997629667,
            0.0011182107945,
            -0.0025459158892,
            0.0011182105207,
            0.0035713825021,
        ],
    ),
}


def crystal(nx):
    xyz = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.21, 0.04, -0.03],
            [-0.68, 1.17, 0.10],
            [-0.55, -0.93, 0.04],
            [-0.21, 2.02, 0.36],
            [-1.67, 1.13, -0.11],
        ]
    ) + np.array([2.2, 1.7, 1.8])
    lattice = np.array([[5.17, 0.0, 0.0], [0.73, 5.26, 0.0], [-0.47, 0.61, 4.19]])
    pos = np.concatenate([xyz + idx * lattice[0] for idx in range(nx)])
    z = np.tile(np.array([6, 8, 7, 1, 1, 1], dtype=np.uint32), nx)
    frame = molpy.Frame({"atoms": {"atomic_number": z, **{axis: pos[:, k].copy() for k, axis in enumerate("xyz")}}})
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix((lattice.T * [nx, 1, 1]).tolist()))
    return frame


def model(temperature=0.0):
    se = atv.semiempirical
    d = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, electronic_temperature=temperature)
    d.set_convergence(1e-11)
    d.set_max_iter(300)
    d.set_ewald(12.0, 1e-12)
    return d


@pytest.mark.parametrize("nx", PINS)
def test_calc_energy_and_atomic_populations(nx):
    energy, scc, charges, _, _ = PINS[nx]
    frame = crystal(nx)
    d = model()
    d.calc_energy(frame)
    assert d.last_scc_residual() <= 1e-11
    np.testing.assert_array_equal(d.last_occupations(), [2.0] * (9 * nx) + [0.0] * (6 * nx))
    np.testing.assert_allclose([d.last_energy(), frame.meta["energy"]], energy, atol=1e-5, rtol=0)
    np.testing.assert_allclose(d.last_e_scc(), scc * 27.211386245988, atol=1e-5, rtol=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-5, rtol=0)
    np.testing.assert_allclose(d.last_charges(), charges, atol=1e-5, rtol=0)
    assert d.last_e_disp() == 0.0


@pytest.mark.parametrize("nx", PINS)
def test_calc_forces(nx):
    frame = crystal(nx)
    forces = model().calc_forces(frame)
    np.testing.assert_allclose(forces, PINS[nx][3], atol=1e-4, rtol=0)
    np.testing.assert_array_equal(np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), forces)


@pytest.mark.parametrize("nx", PINS)
def test_calc_stress_and_extensive_virial(nx):
    frame = crystal(nx)
    stress = model().calc_stress(frame)
    xx, yy, zz, xy, xz, yz = stress
    np.testing.assert_allclose([xx, xy, xz, xy, yy, yz, xz, yz, zz], PINS[nx][4], atol=1e-5, rtol=0)
    np.testing.assert_allclose(frame.meta["stress"], np.asarray(stress) * (5.17 * 5.26 * 4.19 * nx), atol=1e-12, rtol=0)


def test_mesh_stress_and_return_to_gamma():
    d = model()
    se = atv.semiempirical
    frame = crystal(1)
    for folded in (False, True):
        mesh = se.MonkhorstPack((3, 1, 1), time_reversal=folded)
        d.set_k_points(mesh)
        assert d.k_points.time_reversal == folded
        stress = d.calc_stress(frame)
        assert len(stress) == 6
        assert np.isfinite(stress).all()
        assert d.last_energy() == frame.meta["energy"]
        np.testing.assert_array_equal(frame["atoms"]["charge"], d.last_charges())
        assert d.calc_forces(frame).shape == (6, 3)
        with pytest.raises(ValueError, match="cluster"):
            se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster).set_k_points(mesh)
    d.set_k_points(se.MonkhorstPack())
    d.calc_energy(frame)
    assert d.last_energy() == pytest.approx(PINS[1][0], abs=1e-5, rel=0)


@pytest.mark.parametrize("n", [1, 2])
def test_low_temperature_carbon_keeps_four_electrons(n):
    # The cubic cell leaves a partially occupied multiplet at the Fermi level.
    atoms = {"atomic_number": np.array([6], dtype=np.uint32), **{axis: np.ones(1) for axis in "xyz"}}
    frame = molpy.Frame({"atoms": atoms})
    frame.box = molpy.Box.cube(3.5)
    frame.meta["units_style"] = "electronic"
    d = model(0.01)
    d.set_k_points(atv.semiempirical.MonkhorstPack((n, n, n)))
    d.calc_energy(frame)
    assert d.last_electron_count() == pytest.approx(4.0, abs=1e-10, rel=0)
    assert d.last_entropy() > 0.0


def test_thermal_results_follow_the_mesh():
    frame = crystal(1)
    d = model(20000.0)
    mesh = atv.semiempirical.MonkhorstPack
    for sampling, points in [(mesh(), 1), (mesh((3, 1, 1)), 2), (mesh(), 1)]:
        d.set_k_points(sampling)
        assert d.last_occupations().size == 0
        assert d.last_electron_count() == d.last_entropy() == 0.0
        assert d.last_scc_iterations() == 0
        d.calc_energy(frame)
        assert d.last_occupations().shape == (points * 15,)
        assert d.last_electron_count() == pytest.approx(18.0)
        assert d.last_entropy() > 0.0
        assert frame.meta["energy"] == d.last_energy() < d.last_internal_energy()


def test_coincident_periodic_atoms():
    frame = crystal(1)
    for axis, shift in zip("xyz", [5.17, 0.0, 0.0], strict=True):
        values = np.array(frame["atoms"][axis])
        values[1] = values[0] + shift
        frame["atoms"][axis] = values
    with pytest.raises(ValueError, match="coincident"):
        model().calc_energy(frame)


@needs("ATV_BUILD_POTENTIALS")
def test_driver_uses_registered_image_rows():
    d = model()
    frame = crystal(1)
    frame.meta["units_style"] = "metal"
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(d.neighbor_cutoff, 0.3))
    driver.set_evaluator(d).run(frame)
    np.testing.assert_allclose(frame.meta["energy"], PINS[1][0], atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), PINS[1][3], atol=1e-4, rtol=0
    )


@needs("ATV_BUILD_POTENTIALS")
@pytest.mark.parametrize(
    "units, cutoff, pressure_per_ev_a3", [("electron", 30.0, 1.602176634e11), ("nano", 1.6, 1.602176634e5)]
)
def test_driver_converts_periodic_water_cell_and_image_range(units, cutoff, pressure_per_ev_a3):
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
                "x": np.array([1.0, 1.98, 0.74]),
                "y": np.array([1.0, 1.02, 1.96]),
                "z": np.array([1.0, 0.97, 1.12]),
            }
        }
    )
    frame.box = crystal(1).box
    frame.meta["units_style"] = "electronic"
    water = atv.units.convert(frame, units)
    reference = model()
    forces = reference.calc_forces(frame)
    stress = reference.calc_stress(frame)

    d = model()
    driver = atv.Evaluate(units=units).set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    driver.set_evaluator(d).run(water)
    result = atv.units.convert(water, "electronic")
    assert result.meta["energy"] == pytest.approx(frame.meta["energy"], abs=1e-10, rel=0)
    np.testing.assert_allclose(result["atoms"]["charge"], frame["atoms"]["charge"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        np.column_stack([result["atoms"]["f" + axis] for axis in "xyz"]), forces, atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(result.meta["stress"], frame.meta["stress"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.asarray(d.last_stress()) / pressure_per_ev_a3, stress, atol=1e-12, rtol=0)


@needs("ATV_BUILD_POTENTIALS")
def test_driver_rejects_short_bohr_cutoff_even_with_skin():
    d = model()
    frame = atv.units.convert(crystal(1), "electron")
    # The same number of Bohr as Å is too short, even when the skin spans the difference.
    driver = atv.Evaluate(units="electron").set_neighbor(atv.neighbor.NeighborList(d.neighbor_cutoff, 16.0))
    with pytest.raises(RuntimeError, match="cutoff"):
        driver.set_evaluator(d).run(frame)


def test_driver_requires_neighbor_list():
    frame = crystal(1)
    frame.meta["units_style"] = "metal"
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        atv.Evaluate(units="metal").set_evaluator(model()).run(frame)


def test_cell_tilt_refreshes_reciprocal_vectors_at_fixed_volume():
    d = model()
    frame = crystal(1)
    original = frame.box
    d.calc_stress(frame)
    cell = np.array(original.matrix)
    cell[0, 1] += 0.4
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    fresh = model()
    expected = fresh.calc_stress(frame)
    np.testing.assert_allclose(d.calc_stress(frame), expected, atol=1e-12, rtol=0)
    assert d.last_energy() == pytest.approx(fresh.last_energy(), abs=1e-10, rel=0)
    frame.box = original
    xx, yy, zz, xy, xz, yz = d.calc_stress(frame)
    np.testing.assert_allclose([xx, xy, xz, xy, yy, yz, xz, yz, zz], PINS[1][4], atol=1e-5, rtol=0)
    assert d.last_energy() == pytest.approx(PINS[1][0], abs=1e-5, rel=0)


def test_changed_cell_and_ewald_split_refresh_the_same_method():
    d = model()
    d.calc_energy(crystal(1))
    d.set_ewald(10.0, 1e-12)
    d.calc_energy(crystal(2))
    assert d.last_energy() == pytest.approx(PINS[2][0], abs=1e-5, rel=0)
    d.calc_energy(crystal(1))
    assert d.last_energy() == pytest.approx(PINS[1][0], abs=1e-5, rel=0)


@needs("ATV_BUILD_POTENTIALS")
def test_driver_rejects_short_neighbor_list():
    frame = crystal(1)
    frame.meta["units_style"] = "metal"
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
    with pytest.raises(RuntimeError, match="cutoff"):
        driver.set_evaluator(model()).run(frame)


@needs("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")
def test_deform_expands_reciprocal_table_before_attached_force():
    frame = crystal(1)
    frame.meta["units_style"] = "metal"
    atoms = frame["atoms"]
    for axis in "xyz":
        atoms["v" + axis] = np.zeros(6)
    atoms["mass"] = np.array([12.0, 16.0, 14.0, 1.0, 1.0, 1.0])
    atoms["tag"] = np.arange(1, 7, dtype=np.int32)
    atoms["type_id"] = np.ones(6, dtype=np.uint32)
    d = model()
    dt = 1e-6
    sim = atv.md.MD(dt=dt, units="metal")
    sim.set_neighbor(atv.neighbor.NeighborList(d.neighbor_cutoff, 0.3)).set_evaluator(d)
    sim.set_deform("erate", (5.30 / 5.17 - 1) / dt, dt, 0)
    sim.run(frame, 1)
    assert frame.box.matrix[0][0] == pytest.approx(5.30)
    fresh = model()
    expected = fresh.calc_forces(frame.copy())
    assert d.last_energy() == pytest.approx(fresh.last_energy(), abs=1e-10, rel=0)
    np.testing.assert_allclose(np.column_stack([frame["atoms"]["f" + a] for a in "xyz"]), expected, atol=1e-9, rtol=0)
