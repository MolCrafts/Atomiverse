"""Public periodic non-SCC DFTB entries on a triclinic water cell."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

s = atv.semiempirical
L = 1.8897261245650618
XYZ = np.array([[3.1, 3.2, 3.0], [4.94, 3.34, 3.09], [2.58, 4.98, 3.22]])
CELL = np.array([[8.4, 0, 0], [0.45, 9.2, 0], [-0.31, 0.28, 9.7]])
# DFTB+ 26.1, mio-1-1, SCC=No, O:p H:s, Fermi 0 K, IndependentKFilling=No.
# GEN in angstrom = (XYZ and CELL rows in Bohr) * 0.529177249.
# KPointsAndWeights along x: 0, (-1/3,0) with weights 2:1, -1/4, (0,1/2).
# results.tag mermin_energy, eigenvalues, gross_atomic_charges, forces, stress
# in eV, e and Angstrom using 27.211386245988 eV/Ha. Four doubly occupied
# bands per k and two empty. The full mesh repeats the -1/3 spectrum at +1/3.
PINS = {
    "gamma": (
        -111.56775754901429,
        [
            -24.792784546376982,
            -12.370936210264377,
            -10.444453926182245,
            -9.037541177303375,
            8.639044987617803,
            13.495057473404346,
        ],
        [-0.76618488395442, 0.383444283603768, 0.382740600350647],
        [
            0.060184995626482815,
            0.6543575882673448,
            0.0832116870255632,
            0.07528003942148706,
            -0.2587628849838341,
            -0.02458536608957845,
            -0.13546503504796836,
            -0.39559470328351437,
            -0.058626320935984855,
        ],
        [
            0.005745682165755932,
            -0.001007385551336576,
            -0.00010711682598412108,
            -0.001007379836681981,
            -0.002792256668840293,
            -0.0005414006489663943,
            -0.0001071163964125492,
            -0.0005414007568982667,
            -0.00009442169123290372,
        ],
    ),
    "fold3": (
        -111.60438150953541,
        [
            -24.788253487504846,
            -12.399301549244985,
            -10.448134408255125,
            -9.037494385512936,
            8.566110892919653,
            13.636858854478422,
            -24.792784546376982,
            -12.370936210264377,
            -10.444453926182218,
            -9.037541177303375,
            8.639044987617803,
            13.495057473404374,
        ],
        [-0.763855117531821, 0.381606394766945, 0.382248722764872],
        [
            -0.04420348730062201,
            0.657256005038697,
            0.0856516348082937,
            0.20633950487510008,
            -0.24728788138634386,
            -0.025835945869870567,
            -0.16213601757447665,
            -0.40996812365235047,
            -0.05981568893842298,
        ],
        [
            0.0021975181901287724,
            -0.0011188869933510199,
            -0.00007895664073040873,
            -0.0011188873611868947,
            -0.0029353495332571813,
            -0.0005515001827607637,
            -0.00007895669332291303,
            -0.0005515002907201972,
            -0.00009580818749000315,
        ],
    ),
    "shift2": (
        -111.60440910115291,
        [
            -24.789765320106042,
            -12.389842743894494,
            -10.44692357555472,
            -9.037509996640924,
            8.589987362278135,
            13.590027803602439,
        ],
        [-0.763852027163248, 0.381603657968271, 0.382248369194972],
        [
            -0.04442479871320714,
            0.6572733026773159,
            0.08565697914764377,
            0.20658154823638203,
            -0.24730196962860426,
            -0.025840416766936602,
            -0.16215674952317374,
            -0.40997133304871314,
            -0.05981656238070737,
        ],
        [
            0.0021930995889177496,
            -0.0011188658933987223,
            -0.00007887453701500305,
            -0.0011188662593250606,
            -0.0029354215493961745,
            -0.0005515096087193039,
            -0.00007887458945570486,
            -0.0005515097166788844,
            -0.0000958111027140632,
        ],
    ),
    "center2": (
        -111.60435397290182,
        [
            -24.792784546376982,
            -12.370936210264377,
            -10.444453926182218,
            -9.037541177303375,
            8.639044987617803,
            13.495057473404374,
            -24.786740172125498,
            -12.408763791842219,
            -10.44932955927843,
            -9.037478760768233,
            8.542645257236765,
            13.683277956714191,
        ],
        [-0.763858198112885, 0.381609122575413, 0.382249075537468],
        [
            -0.04398296517136797,
            0.6572387943965333,
            0.08564630938161238,
            0.20609829335035867,
            -0.24727387717415714,
            -0.02583149058145494,
            -0.16211532817899152,
            -0.4099649172223757,
            -0.059814818800157606,
        ],
        [
            0.002201925061532088,
            -0.0011189079220030977,
            -0.0000790384321374151,
            -0.0011189082917376105,
            -0.0029352775742845947,
            -0.0005514907959986063,
            -0.00007903848488085919,
            -0.0005514909039579242,
            -0.00009580528306429075,
        ],
    ),
}
MESHES = {"gamma": (1, False), "fold3": (3, False), "shift2": (2, False), "center2": (2, True)}


def _water(copies=1, wrapped=False):
    cell = CELL.copy()
    cell[0] *= copies
    xyz = np.vstack([XYZ + i * CELL[0] for i in range(copies)])
    if wrapped:
        xyz[1] += cell[1] - cell[0]
    atoms = {"atomic_number": np.tile(np.array([8, 1, 1], dtype=np.uint32), copies)}
    atoms.update({key: col.copy() for key, col in zip("xyz", xyz.T / L, strict=True)})
    f = molpy.Frame({"atoms": atoms})
    f.meta["units_style"] = "electronic"
    f.box = molpy.Box(molpy.core.Cell.matrix((cell.T / L).tolist()))
    return f


def _method(case, temperature=0.0, sk_set=s.DftbSkSet.mio):
    nx, center = MESHES[case]
    method = s.DFTB0(boundary=s.DftbBoundary.lattice, sk_set=sk_set, electronic_temperature=temperature)
    method.set_k_points(s.MonkhorstPack((nx, 1, 1), gamma_centered=center))
    return method


@pytest.mark.parametrize("case", PINS)
def test_calc_forces(case):
    method = _method(case)
    frame = _water()
    energy, bands, q, force, _ = PINS[case]
    np.testing.assert_allclose(method.calc_forces(frame).ravel(), force, atol=1e-4, rtol=0)
    assert abs(method.last_energy() - energy) < 1e-5
    np.testing.assert_allclose(method.last_eigenvalues(), np.reshape(bands, (-1, 6)), atol=1e-5, rtol=0)
    np.testing.assert_allclose(method.last_charges(), q, atol=1e-5, rtol=0)
    assert abs(sum(method.last_charges())) < 1e-7
    np.testing.assert_array_equal(method.last_occupations(), np.tile([2, 2, 2, 2, 0, 0], len(bands) // 6))
    assert method.last_entropy() == 0
    assert method.last_internal_energy() == method.last_energy()


@pytest.mark.parametrize("case", PINS)
def test_calc_stress(case):
    method = _method(case)
    frame = _water(wrapped=True)
    frame["atoms"]["fx"] = np.ones(3)
    stress = method.calc_stress(frame)
    np.testing.assert_array_equal(stress, method.last_stress())
    xx, yy, zz, xy, xz, yz = stress
    np.testing.assert_allclose([xx, xy, xz, xy, yy, yz, xz, yz, zz], PINS[case][4], atol=1e-5, rtol=0)
    np.testing.assert_allclose(frame.meta["stress"], np.array(stress) * np.linalg.det(CELL / L), atol=1e-10, rtol=0)
    np.testing.assert_array_equal(frame["atoms"]["fx"], np.ones(3))


def test_full_mesh_and_gamma_replica():
    # DFTB+ 26.1 also evaluated these decks with three equal weights and
    # with 3a and three copies at Gamma. Zone folding preserves multiplicity.
    method = _method("fold3")
    method.set_k_points(s.MonkhorstPack((3, 1, 1), time_reversal=False))
    frame = _water()
    forces = method.calc_forces(frame)
    bands = method.last_eigenvalues()
    charges = method.last_charges()
    stress = method.calc_stress(frame)
    energy = method.last_energy()
    e, b, q, f, _ = PINS["fold3"]
    assert abs(energy - e) < 1e-5
    np.testing.assert_allclose(bands, np.reshape(b + b[:6], (3, 6)), atol=1e-5, rtol=0)
    np.testing.assert_allclose(charges, q, atol=1e-5, rtol=0)
    np.testing.assert_allclose(forces.ravel(), f, atol=1e-4, rtol=0)
    method.set_k_points(s.MonkhorstPack())
    assert method.last_eigenvalues().size == 0
    assert np.isnan(method.last_energy())
    replica = _water(3)
    np.testing.assert_allclose(method.calc_forces(replica), np.tile(forces, (3, 1)), atol=1e-4, rtol=0)
    assert abs(method.last_energy() - 3 * energy) < 1e-5
    np.testing.assert_allclose(method.last_eigenvalues()[0], np.sort(bands.ravel()), atol=1e-5, rtol=0)
    np.testing.assert_allclose(method.last_charges(), np.tile(charges, 3), atol=1e-5, rtol=0)
    np.testing.assert_allclose(method.calc_stress(replica), stress, atol=1e-5, rtol=0)


def test_calc_energy_reuses_basis_after_box_change():
    method = _method("gamma")
    frame = _water()
    frame.box = molpy.Box.cube(15.0)
    method.calc_energy(frame)
    assert abs(method.last_energy() - PINS["gamma"][0]) > 1e-3
    method.calc_energy(_water())
    assert abs(method.last_energy() - PINS["gamma"][0]) < 1e-5


@pytest.mark.parametrize("temperature", [0.0, 30000.0])
def test_failed_evaluation_clears_results(temperature):
    method = _method("fold3", temperature)
    frame = _water()
    method.calc_stress(frame)
    frame.meta["energy"] = 42.0
    for k in "xyz":
        frame["atoms"][k][1] = frame["atoms"][k][0]
    with pytest.raises(ValueError, match="coincident"):
        method.calc_energy(frame)
    assert frame.meta["energy"] == 42.0
    assert np.isnan([method.last_energy(), method.last_internal_energy()]).all()
    assert method.last_charges().size == method.last_eigenvalues().size == method.last_occupations().size == 0
    assert method.last_entropy() == method.last_electron_count() == 0
    np.testing.assert_array_equal(method.last_stress(), np.zeros(6))


def test_cluster_rejects_shifted_singleton_without_discarding_results():
    method = s.DFTB0()
    method.set_k_points(s.MonkhorstPack(offsets=(0, 0, 0)))
    assert method.k_points.sample() == ([(0.0, 0.0, 0.0)], [1.0])
    method.calc_energy(_water())
    energy = method.last_energy()
    bands = method.last_eigenvalues()
    with pytest.raises(ValueError, match="lattice"):
        method.set_k_points(s.MonkhorstPack(offsets=(1, 0, 0)))
    assert method.k_points.offsets == [0, 0, 0]
    assert method.last_energy() == energy
    np.testing.assert_array_equal(method.last_eigenvalues(), bands)


def test_set_k_points_rejects_invalid_mesh():
    assert s.DFTB0().boundary == s.DftbBoundary.cluster
    with pytest.raises(ValueError, match="lattice"):
        s.DFTB0().set_k_points(s.MonkhorstPack((3, 1, 1)))
    with pytest.raises(ValueError, match="positive"):
        _method("gamma").set_k_points(s.MonkhorstPack((0, 1, 1)))


def test_unresolved_fermi_level():
    frame = _water()
    frame.box = molpy.Box.cube(30.0)
    frame["atoms"]["atomic_number"] = np.array([6, 8, 8], dtype=np.uint32)
    frame["atoms"]["x"] = np.array([1.0, 10.0, 20.0])
    with pytest.raises(RuntimeError, match="insulating gap"):
        _method("gamma").calc_energy(frame)


def test_launch_publishes_image_forces_and_virial():
    frame = _water()
    method = _method("fold3")
    frame.meta["units_style"] = "metal"
    driver = atv.Evaluate(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
    driver.set_evaluator(method)
    driver.run(frame)
    e, _, _, forces, stress = PINS["fold3"]
    assert abs(frame.meta["energy"] - e) < 1e-5
    force = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    np.testing.assert_allclose(force.ravel(), forces, atol=1e-4, rtol=0)
    np.testing.assert_allclose(
        np.array(frame.meta["stress"]) / np.linalg.det(CELL / L),
        np.array(stress)[[0, 4, 8, 1, 2, 5]],
        atol=1e-5,
        rtol=0,
    )


@needs("ATV_BUILD_MD")
def test_launch_after_md_spatial_sort():
    # The initial neighbour rebuild wraps the first water's second H to
    # the far end of the 3a cell. This moves it past O rows in the bin sort.
    frame = _water(3)
    frame.meta["units_style"] = "metal"
    atoms = frame["atoms"]
    atoms["x"][:] -= 1.5
    atoms["mass"] = np.tile([15.999, 1.008, 1.008], 3)
    frame["atoms"] = atoms
    method = _method("gamma")
    md = atv.md.MD(units="metal")
    md.set_integrator(atv.md.integrator.VelocityVerlet(1e-4))
    md.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
    md.set_evaluator(method)
    md.run(frame, 0)
    energy, _, q, force, _ = PINS["fold3"]
    assert abs(method.last_energy() - 3 * energy) < 1e-5
    # The evaluator sees the sorted order, the driver publishes in input order.
    assert method.last_charges()[2] == pytest.approx(q[0], abs=1e-5)
    result = frame["atoms"]
    np.testing.assert_allclose(result["charge"], np.tile(q, 3), atol=1e-5, rtol=0)
    forces = np.column_stack([result["f" + k] for k in "xyz"])
    np.testing.assert_allclose(forces.ravel(), np.tile(force, 3), atol=1e-4, rtol=0)


@pytest.mark.parametrize("cutoff", [None, 3.0])
def test_launch_requires_list_coverage(cutoff):
    frame = _water()
    frame.meta["units_style"] = "metal"
    driver = atv.Evaluate(units="metal")
    if cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    driver.set_evaluator(_method("gamma"))
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        driver.run(frame)


@pytest.mark.parametrize("table", [s.DftbSkSet.mio, s.DftbSkSet.threeob])
def test_thermal_mesh_units_and_reset(table):
    frame = _water()
    method = _method("fold3", 30000.0, table)
    assert method.sk_set == table
    assert method.electronic_temperature == 30000.0
    assert method.neighbor_cutoff == 0
    result = method.calc_energy(frame)
    assert result.converged
    assert result.energy_ha * 27.211386245988 == pytest.approx(frame.meta["energy"], abs=1e-12)
    assert method.last_energy() == frame.meta["energy"] < method.last_internal_energy()
    assert method.last_eigenvalues().shape == (2, 6)
    occ = method.last_occupations()
    assert occ.shape == (12,)
    assert method.last_entropy() > 0
    internal = method.last_internal_energy()
    cutoff = method.neighbor_cutoff
    converted = atv.units.convert(frame, "electron")
    method.calc_stress(converted)
    assert method.neighbor_cutoff == pytest.approx(cutoff * L)
    assert converted.meta["energy"] == pytest.approx(result.energy_ha)
    assert method.last_internal_energy() * 27.211386245988 == pytest.approx(internal)
    np.testing.assert_allclose(method.last_occupations(), occ, atol=1e-12, rtol=0)
    method.set_k_points(s.MonkhorstPack())
    assert method.neighbor_cutoff == 0
    assert method.last_entropy() == method.last_electron_count() == 0
    assert method.last_occupations().size == method.last_eigenvalues().size == method.last_charges().size == 0
    assert np.isnan([method.last_energy(), method.last_internal_energy()]).all()
    np.testing.assert_array_equal(method.last_stress(), np.zeros(6))
    method.calc_energy(frame)
    assert method.last_occupations().shape == (6,)


def test_thermal_driver_publishes_free_energy_and_extensive_virial():
    frame = _water()
    direct = _method("fold3", 30000.0)
    forces = direct.calc_forces(frame)
    pressure = np.array(direct.calc_stress(frame))
    mounted = _method("fold3", 30000.0)
    frame = _water()
    frame.meta["units_style"] = "metal"
    driver = atv.Evaluate(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
    driver.set_evaluator(mounted)
    driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(direct.last_energy(), abs=1e-10)
    assert mounted.last_internal_energy() == pytest.approx(direct.last_internal_energy(), abs=1e-10)
    np.testing.assert_allclose(frame.meta["stress"], pressure * np.linalg.det(CELL / L), atol=1e-10, rtol=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], direct.last_charges(), atol=1e-10, rtol=0)
    actual = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    np.testing.assert_allclose(actual, forces, atol=1e-10, rtol=0)
