"""Molecular frames and checks shared by the semiempirical tests."""

from __future__ import annotations

import math

import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp

# ── Pinned CH4 oracle (MOPAC AM1 reference 23.2.5, `AM1 1SCF XYZ`) ──

_H = 0.629118  # [A] per-axis H displacement -> C-H = 1.0897 A


def _make_ch4_frame() -> molpy.Frame:
    """Tetrahedral CH4 molpy.Frame (type = atomic number Z; C at origin,
    H along the body diagonals) — the geometry the MOPAC pin was taken at."""
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, _H, -_H, -_H, _H], dtype=np.float64))
    atoms.insert("y", np.array([0.0, _H, -_H, _H, -_H], dtype=np.float64))
    atoms.insert("z", np.array([0.0, _H, _H, -_H, -_H], dtype=np.float64))
    atoms.insert(
        "mass",
        np.array([12.011, 1.008, 1.008, 1.008, 1.008], dtype=np.float64),
    )
    atoms.insert("atomic_number", np.array([6, 1, 1, 1, 1], dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


@pytest.fixture
def ch4_frame() -> molpy.Frame:
    return _make_ch4_frame()


#: The MOPAC water case's cubic cell (isolation only; AM1 here is non-periodic).
_BOX_MOPAC = 30.0  # [Å]
#: Cubic cell of the other water frames.
_BOX_FORCE = 20.0  # [Å]


def _c2v_water_coords(oh_angstrom: float, hoh_degrees: float) -> np.ndarray:
    """Water Cartesians in MOPAC's C2v frame [Å].

    O at the
    origin, H1 on +x at *oh_angstrom*, H2 at the full HOH angle in the xy
    plane. Deriving rather than transcribing keeps this file free of a
    second, rounded copy of the pinned geometry.

    @param oh_angstrom: O-H bond length [Å] (both bonds; C2v).
    @param hoh_degrees: H-O-H bond angle [degrees].
    @return (3, 3) positions [Å]; row 0 = O, rows 1-2 = H.
    """
    theta = math.radians(hoh_degrees)
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [oh_angstrom, 0.0, 0.0],
            [oh_angstrom * math.cos(theta), oh_angstrom * math.sin(theta), 0.0],
        ],
        dtype=np.float64,
    )


def _make_water_frame(coords: np.ndarray, box_angstrom: float) -> molpy.Frame:
    """Water molpy.Frame (O, H, H) at *coords* in a cubic cell.

    @param coords: (3, 3) positions [Å]; row 0 = O, rows 1-2 = H.
    @param box_angstrom: Cubic cell edge [Å]; isolation only.
    @return molpy.Frame with x/y/z/mass/atomic_number columns.
    """
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, key in enumerate(("x", "y", "z")):
        atoms.insert(key, np.ascontiguousarray(coords[:, axis], dtype=np.float64))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008], dtype=np.float64))
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(box_angstrom)
    return frame


def _make_h2_frame(length: float) -> molpy.Frame:
    """H2 along z with bond *length* [Å]."""
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
    for key, column in zip("xyz", ([0.0, 0.0], [0.0, 0.0], [0.0, length]), strict=True):
        atoms.insert(key, np.array(column))
    frame["atoms"] = atoms
    return frame


_ACETATE_Z = [6, 6, 8, 8, 1, 1, 1]
_ACETATE_XYZ = [
    [0.000, 0.000, 0.000],
    [1.520, 0.000, 0.000],
    [2.145, 1.083, 0.000],
    [2.145, -1.083, 0.000],
    [-0.363, 0.000, 1.028],
    [-0.363, -0.890, -0.514],
    [-0.363, 0.890, -0.514],
]
_ACETATE_BONDS = [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (0, 6)]


def _make_acetate_frame(with_bonds: bool = True) -> molpy.Frame:
    """Acetate molpy.Frame: atomic numbers, positions [Å] and, unless
    *with_bonds* is False, the bonds block AM1-BCC types from."""
    xyz = np.array(_ACETATE_XYZ, dtype=np.float64)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, key in enumerate(("x", "y", "z")):
        atoms.insert(key, np.ascontiguousarray(xyz[:, axis]))
    atoms.insert("atomic_number", np.array(_ACETATE_Z, dtype=np.uint32))
    frame["atoms"] = atoms
    if with_bonds:
        bonds = molpy.Block()
        bonds.insert("atomi", np.array([i for i, _ in _ACETATE_BONDS], dtype=np.uint32))
        bonds.insert("atomj", np.array([j for _, j in _ACETATE_BONDS], dtype=np.uint32))
        bonds.insert("type_id", np.zeros(len(_ACETATE_BONDS), dtype=np.uint32))
        frame["bonds"] = bonds
    frame.box = molpy.Box.cube(40.0)
    return frame


_GFN2_WATER = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.10]])


def _gfn_frame(numbers, xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(60.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    return frame


def _assert_gfn1_empty_spectrum(method):
    assert method.last_orbital_energies().size == method.last_occupations().size == 0
    assert np.isnan(method.last_homo_lumo_gap())


def _assert_gfn1_empty(method):
    with pytest.raises(RuntimeError, match="calc_energy"):
        method.last_dipole()
    _assert_gfn1_empty_spectrum(method)
    assert method.last_bond_orders().shape == (0, 0)
    assert method.last_charges().size == 0
    assert np.isnan(method.last_energy()) and np.isnan(method.last_internal_energy())
    assert method.last_electron_count() == method.last_entropy() == 0
    assert method.last_scc_iterations() == method.last_scc_residual() == 0
