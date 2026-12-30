"""Molecular reaction energy through standalone and composed Frame calls."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from gb_obc_helpers import _frame

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

PB = atv.potentials.PbMolecular
# AmberTools 26.0, tleap ff14SB ACE ALA NME, mbondi2. One trajectory
# frame rounded to 0.001 Å. All sites form the cavity even when uncharged.
XYZ = np.array(
    [
        [2, 1, 0],
        [2, 2.09, 0],
        [1.486, 2.454, 0.89],
        [1.486, 2.454, -0.89],
        [3.427, 2.641, 0],
        [4.391, 1.877, 0],
        [3.555, 3.97, 0],
        [2.733, 4.556, 0],
        [4.853, 4.614, 0],
        [5.408, 4.316, 0.89],
        [5.661, 4.221, -1.232],
        [5.123, 4.521, -2.131],
        [6.63, 4.719, -1.206],
        [5.809, 3.141, -1.241],
        [4.713, 6.129, 0],
        [3.601, 6.653, 0],
        [5.846, 6.835, 0],
        [6.737, 6.359, 0],
        [5.846, 8.284, 0],
        [4.819, 8.648, 0],
        [6.36, 8.648, 0.89],
        [6.36, 8.648, -0.89],
    ],
    dtype=float,
)
RADII = [1.2, 1.7, 1.2, 1.2, 1.7, 1.5, 1.55, 1.3, 1.7, 1.2, 1.7, 1.2, 1.2, 1.2, 1.7, 1.5, 1.55, 1.3, 1.7, 1.2, 1.2, 1.2]
METAL = 8.9875517923e9 * 1.602176634e-19 * 1e10
POLAR = -32.77545049893139 * METAL / 18.2223**2  # Grounded neutral pin in PbMolecular.CalcEnergyMatchesPolarWork


def _molecule(xyz, charges, units="metal"):
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    atoms = molpy.Block()
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("type_id", np.arange(len(xyz), dtype=np.uint64))
    atoms.insert("charge", np.asarray(charges, dtype=float))
    atoms.insert("fx", np.arange(len(xyz), dtype=float))
    frame["atoms"] = atoms
    return frame


def _method(kappa=0.0, boundary=PB.Boundary.Grounded, **settings):
    return PB(
        RADII,
        [47, 63, 47],
        [-8, -11, -12.5],
        0.5,
        solute_dielectric=2,
        solvent_dielectric=78.5,
        solvent_probe=1.4,
        ion_probe=2,
        kappa=kappa,
        boundary=boundary,
        **settings,
    )


def test_single_point_writes_only_energy_and_diagnostics():
    frame = _molecule(XYZ, [1] + [0] * 20 + [-1])
    method = _method()
    atv.single_point(frame, method)
    assert frame.meta["energy"] == pytest.approx(POLAR, rel=1e-8, abs=0)
    assert 0 < method.iterations <= 500
    assert 0 <= method.residual <= 1e-12
    np.testing.assert_array_equal(frame["atoms"]["fx"], np.arange(len(XYZ)))


@pytest.mark.parametrize("missing", ["charge", "type_id"])
def test_calc_energy_requires_explicit_columns(missing):
    with pytest.raises(ValueError, match=missing):
        _method().calc_energy(_frame(missing=missing))


def test_calc_energy_rejects_missing_radius():
    frame = _molecule(XYZ, [0] * len(XYZ))
    method = PB(
        [1.2],
        [47, 63, 47],
        [-8, -11, -12.5],
        0.5,
        solute_dielectric=2,
        solvent_dielectric=78.5,
        solvent_probe=1.4,
        ion_probe=2,
        kappa=0,
    )
    with pytest.raises(ValueError, match="radius"):
        method.calc_energy(frame)


def test_calc_energy_rechecks_geometry_and_charges():
    method = _method()
    frame = _molecule(XYZ, [1] + [0] * 21)
    method.calc_energy(frame)
    assert frame.meta["energy"] < 0
    completed = method.iterations, method.residual
    with pytest.raises(ValueError, match="margin"):
        method.calc_energy(_molecule(XYZ + 20, [1] + [0] * 21))
    with pytest.raises(ValueError, match="finite"):
        method.calc_energy(_molecule(XYZ, [np.nan] + [0] * 21))
    assert (method.iterations, method.residual) == completed
    empty = _molecule(XYZ, [0] * 22)
    method.calc_energy(empty)
    assert empty.meta["energy"] == method.iterations == method.residual == 0


def test_calc_energy_does_not_publish_unconverged_result():
    frame = _molecule(XYZ, [1] + [0] * 21)
    frame.meta["energy"] = 123.0
    with pytest.raises(RuntimeError, match="iteration limit"):
        _method(max_iterations=1).calc_energy(frame)
    assert frame.meta["energy"] == 123.0


def test_calc_energy_vanishes_without_contrast():
    frame = _molecule(XYZ, [1] + [0] * 21)
    method = PB(
        RADII,
        [47, 63, 47],
        [-8, -11, -12.5],
        0.5,
        solute_dielectric=2,
        solvent_dielectric=2,
        solvent_probe=1.4,
        ion_probe=2,
        kappa=0,
    )
    method.calc_energy(frame)
    assert frame.meta["energy"] == 0.0


def test_constructor_exposes_read_only_settings():
    method = _method(0.125, PB.Boundary.Screened, tolerance=9e-13, max_iterations=130)
    settings = {
        "radii": RADII,
        "shape": [47, 63, 47],
        "origin": [-8, -11, -12.5],
        "spacing": 0.5,
        "solute_dielectric": 2,
        "solvent_dielectric": 78.5,
        "solvent_probe": 1.4,
        "ion_probe": 2,
        "kappa": 0.125,
        "boundary": PB.Boundary.Screened,
        "tolerance": 9e-13,
        "max_iterations": 130,
    }
    for name, value in settings.items():
        assert getattr(method, name) == value
        with pytest.raises(AttributeError):
            setattr(method, name, value)
    method.radii[0] = 42
    assert method.radii == RADII


def test_evaluate_accepts_run_lengths_and_returns_frame_units():
    frame = _molecule(np.array([[0.0, 0, 0], [0, 0, 4.0]]), [1, -1], "real")
    method = PB(
        [0.15, 0.15],
        [63] * 3,
        [-1.6] * 3,
        0.05,
        solute_dielectric=2,
        solvent_dielectric=78.5,
        solvent_probe=0.14,
        ion_probe=0.15,
        kappa=1.25,
    )
    atv.Evaluate(units="nano").set_evaluator(method).run(frame)
    energy = frame.meta["energy"]
    assert frame.meta["units_style"] == "real"
    PB(
        [1.5, 1.5],
        [63] * 3,
        [-16.0] * 3,
        0.5,
        solute_dielectric=2,
        solvent_dielectric=78.5,
        solvent_probe=1.4,
        ion_probe=1.5,
        kappa=0.125,
    ).calc_energy(frame)
    assert energy == pytest.approx(frame.meta["energy"], rel=1e-10, abs=0)


def test_evaluate_adds_polar_work_without_changing_other_forces():
    # Same neutral grounded 22-site pin as above. The sphere supplies
    # a nonzero independent contribution and all the forces of the sum.
    frame = _molecule(XYZ, [1] + [0] * 20 + [-1])
    sphere = atv.potentials.PbSphere([4, 5, 0], 8, 2, 78.5, 0, 5)
    atv.single_point(frame, sphere)
    energy = frame.meta["energy"]
    forces = [np.array(frame["atoms"][key], copy=True) for key in ("fx", "fy", "fz")]
    assert energy != 0 and np.any(forces)
    method = _method()
    driver = atv.Evaluate(units="metal").set_evaluator(sphere).set_evaluator(method)
    for _ in range(2):
        driver.run(frame)
        polar = frame.meta["energy"] - energy
        assert polar == pytest.approx(POLAR, rel=1e-8, abs=0)
        assert 0 < method.iterations <= method.max_iterations
        assert 0 <= method.residual <= method.tolerance
        for key, expected in zip(("fx", "fy", "fz"), forces, strict=True):
            np.testing.assert_array_equal(frame["atoms"][key], expected)


@pytest.mark.parametrize("missing", ["charge", "type_id"])
def test_evaluate_requires_explicit_columns(missing):
    driver = atv.Evaluate(units="real").set_evaluator(_method())
    with pytest.raises((RuntimeError, ValueError), match=missing):
        driver.run(_frame(missing=missing))
