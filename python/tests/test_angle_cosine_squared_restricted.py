"""Restricted angle energy, force and virial on periodic triples."""

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, molecular, p p p,
# pair_style zero 3.5, angle 1 2 3 type 1, cosine/squared/restricted K=5.
# run 0, thermo_modify norm no. Rows give xyz, theta0 (deg), pe=eangle,
# gather_atoms f and volume * compute pressure NULL angle.
_PINS = {
    "asymmetric-a": (
        [[9.25, 0.25, 0.75], [0.25, 9.75, 0.5], [0.125, 1, 9.875]],
        107,
        2.5354051684130923,
        [
            -2.002347569636728,
            -6.2618869450457675,
            4.514383611544623,
            -3.883340741113654,
            7.014284213636538,
            -1.8324514122130058,
            5.885688310750382,
            -0.7523972685907707,
            -2.6819321993316176,
        ],
        [
            1.2666365307929301,
            -4.071440058261347,
            2.804803527468417,
            6.355936603619614,
            -4.179142086628171,
            -1.0952234433922103,
        ],
    ),
    "asymmetric-b": (
        [[9.25, 0.25, 0.75], [0.25, 9.75, 0.5], [1.5, 0.125, 9.75]],
        107,
        1.9709658191834574,
        [
            2.6122400315014698,
            7.471006490094201,
            -4.493052854182528,
            0.11169578065730423,
            -13.675526951122517,
            5.930685643932991,
            -2.723935812158774,
            6.2045204610283164,
            -1.437632789750463,
        ],
        [
            -6.017159796699938,
            6.062198417932719,
            -0.04503862123278468,
            0.2846440861911948,
            2.696011866994449,
            -2.7856387232476876,
        ],
    ),
    "planar": (
        [[9.25, 9.75, 0.5], [0.25, 9.75, 0.5], [0.25, 1.25, 0.5]],
        107,
        0.4274060686123956,
        [0, -2.923717047227367, 0, -1.9491446981515779, 2.923717047227367, 0, 1.9491446981515779, 0, 0],
        [0, 0, 0, 2.923717047227367, 0, 0],
    ),
    "minimum": (
        [[9.25, 9.75, 0.5], [0.25, 9.75, 0.5], [0.25, 1.25, 0.5]],
        90,
        1.8746997283273223e-32,
        [0, 6.123233995736766e-16, 0, 4.082155997157844e-16, -6.123233995736766e-16, 0, -4.082155997157844e-16, 0, 0],
        [0, 0, 0, -6.123233995736766e-16, 0, 0],
    ),
    "near-zero": (
        [[9.25, 0.25, 0.75], [0.25, 9.75, 0.5], [9.00048828125, 0.37548828125, 0.8134765625]],
        107,
        11972171.98941805,
        [
            -10216258946.1875,
            -10216258946.185547,
            -20432517892.374023,
            2028662844.8125,
            2050554812.9980469,
            4090163641.90625,
            8187596101.375,
            8165704133.1875,
            16342354250.467773,
        ],
        [
            -14238330.872375488,
            -577229.6293029785,
            14815560.500395775,
            13115939.922454834,
            12554744.450668335,
            5692125.516708375,
        ],
    ),
    "near-pi": (
        [[9.25, 0.25, 0.75], [0.25, 9.75, 0.5], [1.50048828125, 9.12548828125, 0.1884765625]],
        107,
        3589287.546990873,
        [
            3062861726.3085938,
            3062861726.3081055,
            6125723452.616211,
            -5508773884.469727,
            -5515337155.019531,
            -11027392674.76416,
            2445912158.161133,
            2452475428.711426,
            4901669222.147949,
        ],
        [
            -4277235.561200619,
            -168782.02266287804,
            4446017.58257246,
            3930057.3491020203,
            3756468.2436027527,
            1711855.6405143738,
        ],
    ),
}


def _frame(xyz):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, column in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, index in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
        angles.insert(key, np.array([index], dtype=np.uint64))
    frame["angles"] = angles
    return frame


@pytest.mark.parametrize("case", _PINS)
@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
def test_run_periodic_bend(case, driver):
    xyz, degrees, energy, forces, virial = _PINS[case]
    frame = _frame(xyz)
    run = driver(device="cpu", units="lj")
    run.set_evaluator(atv.potentials.angle.CosineSquaredRestricted([5.0], [np.deg2rad(degrees)]))
    if driver is atv.md.MD:
        run.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        run.run(frame, 0)
    else:
        run.run(frame)
    for key in ("energy", "energy_angle"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    actual = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    for observed, expected in ((actual.ravel(), forces), (np.asarray(frame.meta["stress"]), virial)):
        values = np.asarray(expected)
        nonzero = values != 0
        np.testing.assert_allclose(observed[nonzero], values[nonzero], rtol=1e-8, atol=0)
        # Exact planar zeros allow roundoff from two products and their sum.
        assert np.all(np.abs(observed[~nonzero]) <= 4 * np.finfo(float).eps * np.max(np.abs(values)))


@pytest.mark.parametrize("end", [0, 1, 3])
def test_run_rejects_singular_geometry(end):
    frame = _frame([[2, 1, 1], [1, 1, 1], [end, 1, 1]])
    run = atv.Evaluate(device="cpu", units="lj")
    run.set_evaluator(atv.potentials.angle.CosineSquaredRestricted([5], [1.8]))
    with pytest.raises(RuntimeError, match="singular bend"):
        run.run(frame)


def test_constructor_preserves_read_only_tables():
    bend = atv.potentials.angle.CosineSquaredRestricted(K=[1, 3], theta0=[0.4, 1.8])
    assert bend.K == [1, 3]
    assert bend.theta0 == [0.4, 1.8]
    with pytest.raises(AttributeError):
        bend.K = [2, 3]
    with pytest.raises(AttributeError):
        bend.theta0 = [0, 1]
    with pytest.raises(ValueError, match="finite"):
        atv.potentials.angle.CosineSquaredRestricted([5], [np.nan])
