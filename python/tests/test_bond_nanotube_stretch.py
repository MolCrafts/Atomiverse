"""Axial stretch of a periodic three-arm junction and isolated tube segments."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from test_pair_mirrors import _frame

# LAMMPS 22 Jul 2025 (2025.7.22.4.0), metal, pair_style zero 26, bond_style mesocnt,
# coeffs C 10 10 14, C 13 4 18, custom 32 14. Run 0 on the periodic junction below.
# Columns: scale, pe, ebond, gather_atoms("f") in atom order, compute pressure NULL bond
# (xx, yy, zz, xy, xz, yz) multiplied by volume / 1.6021765e6 for extensive eV.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/bond_nanotube_stretch.npy")


@pytest.mark.parametrize("md", [False, True])
@pytest.mark.parametrize("pin", _PINS, ids=lambda pin: str(pin[0]))
def test_junction_matches_energy_forces_and_virial(md, pin):
    box = np.array([72.0, 80.0, 96.0])
    origin = np.array([70.0, 76.0, 90.0])
    offsets = np.array([[0, 0, 0], [4, 6, 12], [-8, 8, 14], [6, -12, 4]])
    xyz = (origin + pin[0] * offsets) % box
    # _frame adds 10 Å in each direction.
    frame = _frame(xyz - 10, [0] * 4, None, bonds=[(0, 1), (0, 2), (0, 3)])
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag(box).tolist()))
    frame["bonds"].insert("type_id", np.arange(3, dtype=np.uint64))
    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="metal")
    driver.set_evaluator(atv.potentials.bond.NanotubeStretch([(10, 10, 14.0), (13, 4, 18.0), (32.0, 14.0)]))
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
        driver.run(frame, 0)
    else:
        driver.run(frame)

    forces = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    actual = np.r_[frame.meta["energy"], frame.meta["energy_bond"], forces.ravel(), frame.meta["stress"]]
    expected = pin[1:]
    np.testing.assert_array_equal(actual[expected == 0], 0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)


@pytest.mark.parametrize("row", [(10, 10, 14.0), (13, 4, 18.0)])
@pytest.mark.parametrize("strain", [-0.03125, 0.0, 0.03125])
def test_axial_force_changes_sign_at_equilibrium(row, strain):
    n, m, length = row
    frame = _frame([(0, 0, 0), (length * (1 + strain), 0, 0)], [0, 0], None, bonds=[(0, 1)])
    frame.meta["units_style"] = "metal"
    driver = atv.Evaluate(device="cpu", units="metal")
    driver.set_evaluator(atv.potentials.bond.NanotubeStretch([row]))
    driver.run(frame)
    # Axial force -A strain, Zhigilei et al., Phys. Rev. B 71, 165417 (2005).
    radius = 1.421 * np.sqrt(3 * (n * n + n * m + m * m)) / (2 * np.pi)
    force = -(86.64 + 100.56 * radius) * strain
    np.testing.assert_allclose(frame["atoms"]["fx"], [-force, force], rtol=1e-8, atol=0.0)
    for key in ("fy", "fz"):
        np.testing.assert_array_equal(frame["atoms"][key], [0.0, 0.0])


def test_constructor_requires_integral_indices():
    with pytest.raises(TypeError):
        atv.potentials.bond.NanotubeStretch([(2.5, 4, 14.0)])


def test_missing_carbon_row_reports_raw_bond_type():
    frame = _frame([(0, 0, 0), (14, 0, 0)], [0, 0], None, bonds=[(0, 1)])
    frame.meta["units_style"] = "metal"
    frame["bonds"].insert("type_id", np.array([1], dtype=np.uint64))
    driver = atv.Evaluate(device="cpu", units="metal")
    driver.set_evaluator(atv.potentials.bond.NanotubeStretch([(10, 10, 14.0)]))
    with pytest.raises(ValueError, match="coefficient row for each raw bond type starting at zero"):
        driver.run(frame)
