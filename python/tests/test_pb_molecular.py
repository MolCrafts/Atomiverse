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
# Inverse Å at 150 mM, 300 K using the reference's internal constants.
EPS0 = 8.8542e-12 * 1.6606e-27 * 1e24 / (1.6022e-19**2 * 1e30)
KB = 1.3807e-23 / 1.6606e-27 * 1e-4
KAPPA = (2 * 6.0220e-7 * 150 / (78.5 * EPS0 * KB * 300)) ** 0.5
METAL = 8.9875517923e9 * 1.602176634e-19 * 1e10
REAL = METAL * 1.602176634e-19 * 6.02214076e23 / 4184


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


# Sander 26.0, igb=10 ipb=1 inp=0 npbopt=0 solvopt=2 nfocus=1 accept=1e-12
# fillratio=3 space=0.5 radiopt=0 sasopt=1 smoothopt=0 intopt=1 eneopt=1
# dprob=1.4 iprob=2 epsin=2 epsout=78.5 bcopt=1/4 istrng=0/150 pbtemp=300.
# Trilinear charge contraction of phiform=1 potentials minus the matching
# epsout=2, istrng=0 grid, divided by two. Scaling both permittivities
# and ionic strength together and intersecting the rescaled rounding
# intervals bounds the printed potential error before subtraction.
# At space=0.5, the exported bcopt=4 field carries half the specified
# Debye boundary contribution. By linearity the physical value is
# E1 + (E4 - E1) / 0.5. Also pin unmodified E4 at space=1 below.
@pytest.mark.parametrize(
    "net, screened, salt, reference",
    [
        (0, False, False, -32.77545049893139),
        (0, False, True, -32.838920189573514),
        (0, True, False, 2 * (-33.58661497193603) - (-32.77545049893139)),
        (0, True, True, 2 * (-33.66802591126796) - (-32.838920189573514)),
        (1, False, False, -20.15263863456829),
        (1, False, True, -20.201039813834825),
        (1, True, False, 2 * (-23.068979820738434) - (-20.15263863456829)),
        (1, True, True, 2 * (-23.18477713066312) - (-20.201039813834825)),
    ],
)
def test_calc_energy_matches_polar_work(net, screened, salt, reference):
    frame = _molecule(XYZ, [1] + [0] * 20 + [net - 1], "real" if net else "metal")
    method = _method(KAPPA if salt else 0.0, PB.Boundary.Screened if screened else PB.Boundary.Grounded)
    if screened:
        atv.single_point(frame, method)
    else:
        method.calc_energy(frame)
    scaled = frame.meta["energy"] * 18.2223**2 / (REAL if net else METAL)
    assert scaled == pytest.approx(reference, rel=1e-8, abs=0.0)
    assert 0 < method.iterations <= 500
    assert 0 <= method.residual <= 1e-12
    np.testing.assert_array_equal(frame["atoms"]["fx"], np.arange(len(XYZ)))


# Same AmberTools 26.0 deck, fillratio=4, space=1, bcopt=4. Both
# exported grids have origin (-12,-19,-17) and 31 x 47 x 31 unknowns.
@pytest.mark.parametrize(
    "net, salt, reference",
    [
        (0, False, -36.14266632924233),
        (0, True, -36.24773510325707),
        (1, False, -26.766677750021103),
        (1, True, -26.94913784373503),
    ],
)
def test_calc_energy_matches_unscaled_screened_boundary(net, salt, reference):
    frame = _molecule(XYZ, [1] + [0] * 20 + [net - 1])
    method = PB(
        RADII,
        [31, 47, 31],
        [-12, -19, -17],
        1.0,
        solute_dielectric=2,
        solvent_dielectric=78.5,
        solvent_probe=1.4,
        ion_probe=2,
        kappa=KAPPA if salt else 0.0,
        boundary=PB.Boundary.Screened,
    )
    atv.single_point(frame, method)
    assert frame.meta["energy"] * 18.2223**2 / METAL == pytest.approx(reference, rel=1e-8, abs=0.0)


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


def test_calc_energy_centered_sphere_separates_mesh_and_boundary_errors():
    # Matching radial potential and normal displacement at a for q=1.
    a = 2.8
    exact = METAL * (1 / (78.5 * (1 + KAPPA * a)) - 1 / 2) / (2 * a)

    def error(h, half_width, boundary):
        frame = _molecule(np.zeros((1, 3)), [1])
        n = round(2 * half_width / h) - 1
        method = PB(
            [1.4],
            [n] * 3,
            [-half_width] * 3,
            h,
            solute_dielectric=2,
            solvent_dielectric=78.5,
            solvent_probe=1.4,
            ion_probe=1.4,
            kappa=KAPPA,
            boundary=boundary,
        )
        method.calc_energy(frame)
        return abs(frame.meta["energy"] - exact)

    fine = error(0.375, 12, PB.Boundary.Screened)
    assert fine < error(1.5, 12, PB.Boundary.Screened)
    assert fine < 0.04 * abs(exact)
    assert error(0.5, 12, PB.Boundary.Grounded) < error(0.5, 6, PB.Boundary.Grounded)


def test_constructor_exposes_read_only_settings():
    method = _method(KAPPA, PB.Boundary.Screened, tolerance=9e-13, max_iterations=130)
    settings = {
        "radii": RADII,
        "shape": [47, 63, 47],
        "origin": [-8, -11, -12.5],
        "spacing": 0.5,
        "solute_dielectric": 2,
        "solvent_dielectric": 78.5,
        "solvent_probe": 1.4,
        "ion_probe": 2,
        "kappa": KAPPA,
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


@pytest.mark.parametrize("solvent_probe, kappa", [(1.5, 0.0), (1.4, 0.125)])
def test_evaluate_preserves_grid_aligned_exclusions_across_axes_and_units(solvent_probe, kappa):
    # A radius of six mesh steps includes the entire squared-distance shell 36.
    # Increasing it by 0.02 steps reaches no new shell. With salt, only the ion
    # surface is aligned, and the solvent radius stays below sqrt(34) steps.
    energies = []
    for units, divisor, radius in [("real", 1, 1.51), ("real", 1, 1.5), ("nano", 10, 1.5)]:
        method = PB(
            [radius / divisor] * 2,
            [63] * 3,
            [-16 / divisor] * 3,
            0.5 / divisor,
            solute_dielectric=2,
            solvent_dielectric=78.5,
            solvent_probe=solvent_probe / divisor,
            ion_probe=1.5 / divisor,
            kappa=kappa * divisor,
        )
        driver = atv.Evaluate(units=units).set_evaluator(method)
        for direction in np.eye(3):
            frame = _molecule(np.array([np.zeros(3), 4 * direction]), [1, -1], "real")
            driver.run(frame)
            energies.append(frame.meta["energy"])
    np.testing.assert_allclose(energies, energies[0], rtol=1e-10, atol=0)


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
        polar = (frame.meta["energy"] - energy) * 18.2223**2 / METAL
        assert polar == pytest.approx(-32.77545049893139, rel=1e-8, abs=0)
        assert 0 < method.iterations <= method.max_iterations
        assert 0 <= method.residual <= method.tolerance
        for key, expected in zip(("fx", "fy", "fz"), forces, strict=True):
            np.testing.assert_array_equal(frame["atoms"][key], expected)


@pytest.mark.parametrize("missing", ["charge", "type_id"])
def test_evaluate_requires_explicit_columns(missing):
    driver = atv.Evaluate(units="real").set_evaluator(_method())
    with pytest.raises((RuntimeError, ValueError), match=missing):
        driver.run(_frame(missing=missing))
