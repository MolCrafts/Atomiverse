"""Non-SCC formamide and a distorted dimer with ordered CHNO pairs."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

s = atv.semiempirical
A = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.21, 0.04, -0.03],
        [-0.68, 1.17, 0.10],
        [-0.55, -0.93, 0.04],
        [-0.21, 2.02, 0.36],
        [-1.67, 1.13, -0.11],
    ]
)
B = A * [-1, -1, 1] + [0.45, 0.21, 3.26]
B[1] += [0.047, -0.021, 0.083]
B[4] += [-0.028, 0.036, -0.052]

# DFTB+ 26.1 library, A and stacked A,B in Å (1.8897261245650618 Bohr/Å).
# SCC=No, neutral, H:s C/O/N:p, RelativelyRobust, Fermi 0 K, FiniteDiff
# delta=2^-13 Bohr. get_energy (27.211386245988 eV/Ha), get_gross_charges
# (e), -get_gradients (eV/Å). Integer fillings, no dispersion or fields.
# 3ob-3-1
MONOMER = (
    -233.74859746690154,
    [
        0.6356961365721125,
        -0.880462043414594,
        -0.3233783031771571,
        0.07144213216165285,
        0.2520315359651689,
        0.24467054189281157,
    ],
    [
        [-6.148820374898502, 2.0978697750343986, 0.5775895700420839],
        [6.899324507266298, -0.39097481467285844, -0.009467025427941186],
        [-0.3273447824951849, -1.839827938618939, -0.2914683194218281],
        [-0.44065982477389615, -0.6075289441446717, -0.3913700905964924],
        [0.07020654421586404, 0.3489586240999022, -0.29910273077703314],
        [-0.052706069314578385, 0.39150329830216973, 0.4138185961812108],
    ],
)
DIMER = (
    -467.0512425109384,
    [
        0.6360404121291142,
        -0.88051060827092,
        -0.32355493870264773,
        0.07144368804889645,
        0.25203489397198,
        0.24467058717669465,
        0.6267377623222428,
        -0.8154418136081787,
        -0.3654213993094153,
        0.059753402671304356,
        0.25064781593218044,
        0.24360019763874408,
    ],
    [
        [-6.148854632197238, 2.095098165313139, 0.5785452203253585],
        [6.902808612929022, -0.3900197200204118, -0.01615146462752314],
        [-0.3299052858072626, -1.8341854739820596, -0.301918618247168],
        [-0.4407845991544448, -0.6075669284168699, -0.3927349730439618],
        [0.07031784814395187, 0.3490224313541026, -0.29893604327120754],
        [-0.05275984614930807, 0.3915472847499512, 0.41357214200603215],
        [9.714068355219343, -1.583579922729197, 0.4196191363884695],
        [-11.397292280309061, 0.45986568393609983, 0.36523513292749027],
        [1.6534953126603111, 2.353098455521724, -0.6319532376008188],
        [0.5513866692477452, 0.7444908079162914, -0.46285328066019077],
        [-0.53228442707437, -1.4437391199784286, 0.02065532434437817],
        [0.009804272491317951, -0.5340316636643381, 0.3069206614591407],
    ],
)
# mio-1-1
MIO = (
    -233.30185588590453,
    [
        0.5873749913825319,
        -0.8377522032073945,
        -0.2855440777188716,
        0.07231339879392618,
        0.23473297803868343,
        0.22887491271112315,
    ],
    [
        [-5.672078513069849, 2.4818355664852705, 0.5991229178967231],
        [6.386299889018649, -0.29276859154192414, -0.007200093784751543],
        [0.1308021450794383, -2.5172337843113164, -0.36760378704266017],
        [-0.6210620536333964, -0.8900951709924296, -0.38355868508776453],
        [0.3553393372556098, 0.8470752741915109, -0.1356106408723707],
        [-0.5793008046504527, 0.37118670616888855, 0.2948502888908244],
    ],
)


def _frame(xyz, order=slice(None)):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([6, 8, 7, 1, 1, 1] * (len(xyz) // 6), dtype=np.uint32)[order])
    for axis, values in zip("xyz", xyz[order].T, strict=True):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    return frame


@pytest.mark.parametrize("xyz,pin", [(A, MONOMER), (np.vstack((A, B)), DIMER)])
def test_calc_forces_threeob(xyz, pin):
    method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
    assert method.sk_set == s.DftbSkSet.threeob
    energy, charges, forces = pin
    for order in (np.arange(len(xyz)), np.arange(len(xyz))[::-1]):
        frame = _frame(xyz, order)
        actual = method.calc_forces(frame)
        assert abs(method.last_energy() - energy) < 1e-5
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_allclose(method.last_charges(), np.array(charges)[order], atol=1e-5, rtol=0)
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
        np.testing.assert_allclose(actual, np.array(forces)[order], atol=1e-4, rtol=0)
        for axis, column in zip("xyz", actual.T, strict=True):
            np.testing.assert_array_equal(frame["atoms"]["f" + axis], column)


@pytest.mark.parametrize("kwargs", [{}, {"sk_set": s.DftbSkSet.mio}])
def test_calc_forces_mio(kwargs):
    method = s.DFTB0(**kwargs)
    assert method.sk_set == s.DftbSkSet.mio
    actual = method.calc_forces(_frame(A))
    assert abs(method.last_energy() - MIO[0]) < 1e-5
    np.testing.assert_allclose(method.last_charges(), MIO[1], atol=1e-5, rtol=0)
    np.testing.assert_allclose(actual, MIO[2], atol=1e-4, rtol=0)


def test_calc_energy_preserves_forces_and_reports_spectrum():
    method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
    frame = _frame(A)
    frame["atoms"]["fx"] = np.arange(len(A), dtype=float)
    method.calc_energy(frame)
    assert abs(frame.meta["energy"] - MONOMER[0]) < 1e-5
    np.testing.assert_allclose(frame["atoms"]["charge"], MONOMER[1], atol=1e-5, rtol=0)
    np.testing.assert_array_equal(frame["atoms"]["fx"], np.arange(len(A)))
    # DFTB+ 26.1 band.out, 3ob-3-1 monomer above. Bands 9 and 10,
    # occupied by 2 and 0 electrons, printed to four decimals in eV.
    bands = method.last_eigenvalues()
    assert bands.shape == (1, 15)
    np.testing.assert_allclose(bands[0, 8:10], [-7.3745, -0.7237], atol=5e-5, rtol=0)


def test_calc_forces_clears_results_after_coincidence():
    method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
    frame = _frame(A)
    old = method.calc_forces(frame)
    for axis in "xyz":
        frame["atoms"][axis][1] = frame["atoms"][axis][0]
    with pytest.raises(ValueError, match="coincident"):
        method.calc_forces(frame)
    assert np.isnan(method.last_energy())
    assert len(method.last_charges()) == 0
    assert method.last_eigenvalues().size == 0
    np.testing.assert_array_equal(frame["atoms"]["fx"], old[:, 0])


@needs("ATV_BUILD_POTENTIALS")
@pytest.mark.parametrize("units,reach", [("electron", 14.0), ("nano", 0.75)])
def test_driver_uses_parent_length_for_list(units, reach):
    frame = atv.units.convert(_frame(A), units)
    method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
    driver = atv.Evaluate(units=units)
    driver.set_neighbor(atv.neighbor.NeighborList(reach, 0.3))
    driver.set_evaluator(method).run(frame)
    result = atv.units.convert(frame, "electronic")
    assert abs(result.meta["energy"] - MONOMER[0]) < 1e-5
    np.testing.assert_allclose(result["atoms"]["charge"], MONOMER[1], atol=1e-5, rtol=0)
    force = np.column_stack([result["atoms"]["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(force, MONOMER[2], atol=1e-4, rtol=0)


@needs("ATV_BUILD_POTENTIALS")
def test_oniom_uses_private_threeob_neighbors_with_link():
    # Replace the last H of formamide by a link cap at the same position.
    # ONIOM requests only a half list for the twelve parent atoms.
    term = s.QmmmOniom([atv.potentials.pair.LJTypeCoeff(1, 1, 0.016, 0.69)], 5.5)
    term.set_evaluator(s.DFTB0(sk_set=s.DftbSkSet.threeob))
    xyz = np.vstack((B, A))
    xyz[11] = xyz[8] + (xyz[11] - xyz[8]) / term.link_scale
    frame = atv.units.convert(_frame(xyz), "metal")
    frame["atoms"]["type_id"] = np.ones(12, np.uint64)
    frame["atoms"]["qm"] = np.array([0] * 6 + [1] * 5 + [0], np.uint64)
    bonds = molpy.Block()
    for key, value in {"atomi": 8, "atomj": 11, "type_id": 1}.items():
        bonds.insert(key, np.array([value], np.uint64))
    frame["bonds"] = bonds
    driver = atv.Evaluate(units="metal").set_evaluator(term)
    driver.set_neighbor(atv.neighbor.NeighborList(5.5, 0.3)).run(frame)
    assert term.last_n_links() == 1
    assert abs(term.last_high_energy() - MONOMER[0]) < 1e-5


@needs("ATV_BUILD_POTENTIALS")
def test_neighbor_cutoff_before_build():
    assert s.DFTB0().neighbor_cutoff == 0
    assert s.DFTB0(boundary=s.DftbBoundary.lattice).neighbor_cutoff == 0
    method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
    with pytest.raises(AttributeError):
        method.neighbor_cutoff = 1.0
    driver = atv.Evaluate(units="metal").set_evaluator(method)
    driver.set_neighbor(atv.neighbor.NeighborList(method.neighbor_cutoff, 0.3))
    frame = _frame(A)
    driver.run(frame)
    assert abs(frame.meta["energy"] - MONOMER[0]) < 1e-5
