"""Rigid NVT against LAMMPS 22 Jul 2025, wheel 2025.7.22.4.0."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

XYZ = np.array([[3.0, 3.0, 3.0], [4.125, 3.0, 3.0], [5.35, 3.3, 3.2], [6.52, 3.5, 3.4], [5.62, 4.4, 3.68]])
VEL = np.array(
    [[0.13, 0.21, -0.16], [0.13, -0.09, 0.24], [-0.17, 0.16, 0.09], [-0.08, -0.21, -0.11], [-0.01, -0.07, -0.06]]
)


def _frame(xyz=XYZ):
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 6, dtype=np.int32))
    atoms.insert("body_id", np.array([7, 7, 23, 23, 23], dtype=np.uint64))
    atoms.insert("type_id", np.ones(5, dtype=np.uint64))
    atoms.insert("mass", np.ones(5))
    for i, k in enumerate("xyz"):
        atoms.insert(k, xyz[:, i].copy())
        atoms.insert("v" + k, VEL[:, i].copy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(12.0)
    return frame


def _driver(rb):
    md = atv.md.MD(units="lj")
    md.set_integrator(rb)
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5, energy_shift=True))
    return md


# Same input as above with molecule IDs 1,2. units lj, periodic, atom sorting off,
# shifted lj/cut 2.5, skin 0.3, timestep .001, rigid/nvt molecule temp .8 .8 .05
# tparam 10 1 3. Unnormalized pe/temp, ke/rigid, erotate/rigid and gather_atoms
# x,v,f. Omega is the minimum-norm fit to v - V = omega x (x - X).
PINS = {
    1: {"kt": 0.03746369366463485, "kr": 0.09764111124037742},
    8: {
        "kr": 0.10107541456055456,
        "x": [3.00108666489277, 4.126079502523041, 5.348429876972857, 6.518906514253984, 5.620497441357347],
    },
    # Same LAMMPS input with timestep 0.005, run 20. The longer drift resolves
    # a change of transverse axes in the linear body's split rotation.
    20: {
        "kt": 0.7896239394184665,
        "kr": 1.0103377445109991,
        "omega": [
            [-0.0031044524618117405, -1.1543948377855793, -0.701680589541064],
            [-0.08388156523303875, 0.39867428604131433, -0.6421733857031504],
        ],
        "x": [
            [3.0347318278610067, 3.037770636797638, 2.970976393461484],
            [4.156126401791041, 2.988843104445416, 3.046509870398558],
            [5.307530774959135, 3.3079789305950578, 3.207341804278058],
            [6.4882799221496015, 3.465871475992839, 3.379972611252932],
            [5.628331073239215, 4.399535852169048, 3.675199320608968],
        ],
        "v": [
            [0.6848609082682616, 0.6366983978051353, -0.4891004573420616],
            [0.5633339526664111, -0.14992791784981485, 0.8055835431217908],
            [-0.7686347601388877, 0.14125314939027148, 0.12898394810604985],
            [-0.5984169059640625, -0.6025119858306435, -0.3549946489905948],
            [0.11885680516827823, -0.025511643514949695, -0.09047238489518539],
        ],
        "f": [
            [0.209665876234418, 0.0019818196587039613, 0.016631670607546414],
            [2.147755340451038, 0.6918022325091767, 0.3335134543369521],
            [0.5957374760618079, 1.800459863471588, 0.9187329486483784],
            [-3.7196411054382272, 1.2890057753362851, 0.1748479160225851],
            [0.7664824126909637, -3.783249690975754, -1.4437259896154622],
        ],
    },
}


# LAMMPS 22 Jul 2025 update 4, same commands and outputs as PINS with
# site 1 at (3.125, 2.625, 2.65), timestep 0.005 and one uninterrupted run 20.
TILTED = {
    "x": [
        [3.1606536272913246, 2.6674768380804488, 2.6253484385637447],
        [4.15515549066366, 2.984209485151337, 3.0422074963139885],
        [5.307561053202267, 3.3079516741472634, 3.2072919519872243],
        [6.488301636996038, 3.4658583346476526, 3.379968413475057],
        [5.628328191846712, 4.399503667973295, 3.6751836996599865],
    ],
    "v": [
        [0.6906541636863434, 0.7497372874151522, -0.38488801434491615],
        [0.5564646425013088, -0.2610206303128791, 0.7032297829302989],
        [-0.7682211389025415, 0.1407692116510911, 0.12785762878995194],
        [-0.5980573101403043, -0.6032446442621828, -0.3553269027966148],
        [0.11915964285519648, -0.026241224491182075, -0.09087249457872039],
    ],
    "f": [
        [0.13287167932435115, 0.041073578817666274, 0.046556650077251474],
        [2.232679650440623, 0.6746382838556552, 0.3229271410545606],
        [0.5857316233159247, 1.777408903020619, 0.8991840019629678],
        [-3.7192823224427363, 1.28893226929682, 0.1747104284366316],
        [0.7679993693618369, -3.78205303499076, -1.4433782215314115],
    ],
    "pe": -4.183001069724479,
    "temp": 0.44460891286329157,
    "kt": 0.7897878205425842,
    "kr": 0.9886478309105822,
    "vcm": [
        [0.6235594030938258, 0.24435832855113643, 0.15917088429269133],
        [-0.41570626872921684, -0.16290555236742424, -0.10611392286179412],
    ],
    "omega": [
        [0.6064213941245952, -0.9009981548302447, -0.7621561051715056],
        [-0.08340718425614481, 0.3980671013685015, -0.6423225590471913],
    ],
}


def test_run_mixed_bodies():
    xyz0 = XYZ.copy()
    xyz0[0] = [3.125, 2.625, 2.65]
    frame = _frame(xyz0)
    rb = atv.md.integrator.RigidNVT(0.8, 0.05, 0.005)
    md = _driver(rb)
    md.run(frame, 20)
    pin = TILTED
    assert rb.body_ids == [7, 23]
    assert frame.meta["energy"] == pytest.approx(pin["pe"], rel=1e-8, abs=0)
    assert rb.translational_energy == pytest.approx(pin["kt"], rel=1e-8, abs=0)
    assert rb.rotational_energy == pytest.approx(pin["kr"], rel=1e-8, abs=0)
    assert rb.temperature == pytest.approx(pin["temp"], rel=1e-8)
    np.testing.assert_allclose(rb.com_velocities, pin["vcm"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(rb.angular_velocities, pin["omega"], rtol=1e-8, atol=1e-10)
    atoms = frame["atoms"]
    for prefix, key in (("", "x"), ("v", "v"), ("f", "f")):
        values = np.column_stack([atoms[prefix + k] for k in "xyz"])
        np.testing.assert_allclose(values, pin[key], rtol=1e-8, atol=0 if key == "f" else 1e-10)
    xyz = np.column_stack([atoms[k] for k in "xyz"])
    for i, j in ((0, 1), (2, 3), (2, 4), (3, 4)):
        assert np.linalg.norm(xyz[i] - xyz[j]) == pytest.approx(np.linalg.norm(xyz0[i] - xyz0[j]), abs=1e-10)


@pytest.mark.parametrize("edit", ["translation", "cell"])
@pytest.mark.parametrize("drop", [0, 3.015625, 3])
def test_run_preserves_baths_across_geometry_refresh(edit, drop):
    # A translation or a larger empty margin leaves every minimum image unchanged.
    frame = _frame()
    if drop:
        atoms = frame["atoms"]
        y = XYZ[:, 1] - drop
        atoms.insert("y", y % 12)
        atoms.insert("iy", (y // 12).astype(np.int32))
        for k in "xz":
            atoms.insert("i" + k, np.zeros(5, dtype=np.int32))
    rb = atv.md.integrator.RigidNVT(0.8, 0.05, 0.005)
    md = _driver(rb)
    md.run(frame, 4)
    atoms = frame["atoms"]
    if drop == 3:
        # One dimer site crossed the lower face. Rewrap it before the edit.
        y = np.asarray(atoms["y"]) + 12 * np.asarray(atoms["iy"])
        atoms.insert("y", y % 12)
        atoms.insert("iy", (y // 12).astype(np.int32))
    if edit == "translation":
        atoms.insert("x", np.asarray(atoms["x"]) + 1.0)
    elif drop:
        frame.box = molpy.Box.from_lengths_tilts([14.0, 12.0, 12.0], [0.0, 0.0, 0.0])
    else:
        frame.box = molpy.Box.cube(14.0)
    md.run(frame, 16)
    pin = PINS[20]
    atoms = frame["atoms"]
    shift = [1.0, 0.0, 0.0] if edit == "translation" else 0.0
    xyz = np.column_stack([atoms[k] for k in "xyz"])
    if drop:
        xyz[:, 1] += 12 * np.asarray(atoms["iy"]) + drop
    np.testing.assert_allclose(xyz, np.asarray(pin["x"]) + shift, rtol=1e-8, atol=1e-10)
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])
    np.testing.assert_allclose(forces, pin["f"], rtol=1e-8, atol=0)
    np.testing.assert_allclose(rb.angular_velocities, pin["omega"], rtol=1e-8, atol=1e-10)
    assert rb.translational_energy == pytest.approx(pin["kt"], rel=1e-8, abs=0)
    assert rb.rotational_energy == pytest.approx(pin["kr"], rel=1e-8, abs=0)
    velocities = np.column_stack([frame["atoms"]["v" + k] for k in "xyz"])
    np.testing.assert_allclose(velocities, pin["v"], rtol=1e-8, atol=1e-10)


def test_set_integrator_borrows_for_one_driver_lifetime():
    rb = atv.md.integrator.RigidNVT(0.8, 0.05, 0.001)
    first = _driver(rb)
    first.run(_frame(), 4)
    with pytest.raises(ValueError, match="already attached"):
        _driver(rb)
    del first
    second = _driver(rb)
    second.run(_frame(), 1)
    assert rb.translational_energy == pytest.approx(PINS[1]["kt"], rel=1e-8, abs=0)
    assert rb.rotational_energy == pytest.approx(PINS[1]["kr"], rel=1e-8, abs=0)


def test_set_integrator_releases_replaced_body_state():
    rb = atv.md.integrator.RigidNVT(0.8, 0.05, 0.001)
    first = _driver(rb)
    first.set_integrator(rb)
    first.set_integrator(atv.md.integrator.RigidNVT(0.8, 0.05, 0.001))
    second = _driver(rb)
    with pytest.raises(ValueError, match="already attached"):
        first.set_integrator(rb)
    second.run(_frame(), 1)
    assert rb.rotational_energy == pytest.approx(PINS[1]["kr"], rel=1e-8, abs=0)


def test_run_reordered_chunks_with_subcycles():
    # Same LAMMPS input and release as PINS, tparam 4 2 5, run 80.
    frame = _frame()
    atoms = frame["atoms"]
    for key in ("tag", "body_id", "x", "y", "z", "vx", "vy", "vz"):
        atoms.insert(key, np.asarray(atoms[key])[[4, 0, 2, 1, 3]])
    rb = atv.md.integrator.RigidNVT(0.8, 0.05, 0.001, tchain=4, titer=2, order=5)
    md = _driver(rb)
    md.run(frame, 13)
    md.run(frame, 67)
    assert rb.body_ids == [7, 23]
    assert frame.meta["energy"] == pytest.approx(-4.13239192165311, rel=1e-8)
    assert rb.translational_energy == pytest.approx(0.5164867100098087, rel=1e-8)
    assert rb.rotational_energy == pytest.approx(0.7382157999984504, rel=1e-8)
    assert frame.meta["kinetic"] == pytest.approx(1.254702510008252, rel=1e-8)


def test_run_initial_image_and_face_crossing():
    frame = _frame()
    atoms = frame["atoms"]
    # Start the dimer across x=12, then drive the trailing atom over the face.
    x = XYZ[:, 0] + 8.99995
    atoms.insert("x", x % 12)
    atoms.insert("ix", (x // 12).astype(np.int32))
    for k in "yz":
        atoms.insert("i" + k, np.zeros(5, dtype=np.int32))
    rb = atv.md.integrator.RigidNVT(0.8, 0.05, 0.001)
    md = _driver(rb)
    md.run(frame, 8)
    atoms = frame["atoms"]
    continuous = np.asarray(atoms["x"]) + 12 * np.asarray(atoms["ix"])
    np.testing.assert_allclose(continuous, np.array(PINS[8]["x"]) + 8.99995, rtol=1e-8)
    assert continuous[0] > 12
    assert rb.rotational_energy == pytest.approx(PINS[8]["kr"], rel=1e-8)


@pytest.mark.parametrize("field", ["body_id", "zero_id", "singleton", "mass"])
def test_run_rejects_invalid_sites(field):
    frame = _frame()
    atoms = frame["atoms"]
    if field == "body_id":
        del atoms["body_id"]
    elif field == "mass":
        atoms.insert("mass", np.array([1.0, 1.0, 1.0, 0.0, 1.0]))
    else:
        atoms.insert("body_id", np.array([7, 7, 23, 23, 0 if field == "zero_id" else 8], dtype=np.uint64))
    with pytest.raises(ValueError, match=r"body_id|mass|two sites"):
        _driver(atv.md.integrator.RigidNVT(0.8, 0.05, 0.001)).run(frame, 1)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("control", ["thermostat", "barostat", "deform"])
def test_set_integrator_rejects_extra_controls(first, control):
    driver = atv.md.MD(units="lj")
    rigid = atv.md.integrator.RigidNVT(0.8, 0.05, 0.001)
    install = {
        "thermostat": lambda: driver.set_thermostat(atv.md.thermostat.NoseHoover(0.8, 0.05, 0.001)),
        "barostat": lambda: driver.set_barostat(atv.md.barostat.BerendsenBarostat(0.0, 1.0, 0.001)),
        "deform": lambda: driver.set_deform("erate", 0.1, 0.001),
    }[control]
    if first:
        driver.set_integrator(rigid)
        with pytest.raises(ValueError, match=r"thermostat|fixed box"):
            install()
    else:
        install()
        with pytest.raises(ValueError, match=r"thermostat|fixed box"):
            driver.set_integrator(rigid)
