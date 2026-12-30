"""Gaussian mixture bending energies, forces and extensive virials."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic cube of side 12,
# pair_style zero 3.5, angle_style gaussian, angle_coeff type T n (A w center_deg)...
# on successive triples, thermo_modify norm no, run 0. Rows hold pe, eangle,
# gather_atoms f by tag (pad to four atoms), volume * compute pressure NULL angle.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_gaussian.npy")
_XYZ = [(11.35, 0.35, 0.65), (0.35, 11.55, 0.45), (1.30, 11.94, 1.49), (1.75, 1.29, 1.21)]
_A = (1.2, [(0.43, 0.51, 88), (0.78, 0.74, 119)])
_B = (0.85, [(0.64, 0.64, 95), (0.51, 0.47, 124)])


@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
@pytest.mark.parametrize(
    "row, points, tables, copies",
    [
        (0, _XYZ, [_A, _B], 1),
        (1, _XYZ, [_B, _A], 1),
        (2, _XYZ, [(2.4, _A[1]), _B], 1),
        (3, _XYZ, [(1.2, [(0.43, 0.79, 88), (0.78, 0.74, 119)]), _B], 1),
        (4, _XYZ, [(1.2, [(0.86, 0.51, 88), (1.56, 0.74, 119)]), _B], 1),
        (5, _XYZ, [_A, (0.85, _B[1][:1])], 1),
        (6, [(11, 4, 3), (0, 4, 3), (0.25, 5, 3)], [_A], 1),
        (7, [(11, 4, 3), (0, 4, 3), (1, 4, 3)], [_A], 1),
        (5, _XYZ, [_A, (0.85, _B[1][:1])], 17),
    ],
    ids=["mixed", "swapped", "temperature", "width", "area", "ragged", "planar", "straight", "batches"],
)
def test_run_periodic_mixture(row, points, tables, copies, md):
    xyz = np.tile(np.asarray(points, dtype=float), (copies, 1))
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("type_id", np.ones(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    types = np.tile(np.arange(len(tables), dtype=np.uint64), copies)
    start = np.repeat(np.arange(copies, dtype=np.uint64) * len(points), len(tables)) + types
    for offset, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, start + offset)
    angles.insert("type_id", types)
    frame["angles"] = angles

    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="lj")
    driver.set_evaluator(
        atv.potentials.angle.Gaussian(
            temperature=[t for t, _ in tables],
            peaks=[[(a, w, np.deg2rad(center)) for a, w, center in peaks] for _, peaks in tables],
        )
    )
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
    pin = _PINS[row]
    expected = np.r_[copies * pin[:2], np.tile(pin[2 : 2 + 3 * len(points)], copies), copies * pin[-6:]]
    for _ in range(2):
        if md:
            driver.run(frame, 0)
        else:
            driver.run(frame)
        forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
        forces = forces[np.argsort(frame["atoms"]["tag"])]
        stress = np.asarray(frame.meta["stress"])
        actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], forces.ravel(), stress]
        np.testing.assert_array_equal(actual[expected == 0], 0.0)
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)
        np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)
        assert abs(stress[:3].sum()) <= 1e-12


def test_constructor_owns_read_only_tables():
    term = atv.potentials.angle.Gaussian([1.2], [[(0.5, 0.7, 1.9)]])
    assert term.temperature == [1.2]
    np.testing.assert_array_equal(term.peaks, [[[0.5, 0.7, 1.9]]])
    for name in ("temperature", "peaks"):
        values = getattr(term, name)
        values.clear()
        assert len(getattr(term, name)) == 1
        with pytest.raises(AttributeError):
            setattr(term, name, values)
