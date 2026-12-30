"""Supplied IFCs against independent scalar harmonic Bloch roots."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_VIB")

import atomiverse as atv

UNITS = "eV/Angstrom^2"
PAIRS = ((7.5, 3.25), (2.0, 0.75), (1.5, -0.5))
Q = np.array([0, 1 / 8, 1 / 4, 1 / 2, 0.137, -0.137, 1.137])

# Python 3.12.3 scalar math, CODATA 2014, F = sqrt(e * 1e20 * N_A * 1e3)/(2*pi*c*100).
# Output in cm^-1 for the first five q, sign(lambda) F sqrt(abs(lambda)).
# A = 12.011 u (C), B = 28.085 u (Si), springs above in eV/Å². For each pair k,l,
# T=(k+l)(1/A+1/B), P=4kl sin²(pi q)/(AB), r=(T+sqrt(T²-4P))/2, roots r,P/r.
F = 521.4709003339824
ALTERNATING = [
    [0, 0, 0, 179.7851453560723, 298.1399350127992, 589.4650191275716],
    [
        -52.404926057516306,
        47.14407652348612,
        96.20093378579112,
        187.26712142230892,
        294.3889551226129,
        581.562025164823,
    ],
    [
        -90.15959226467031,
        90.24908961492896,
        184.66922858926614,
        201.1254597708496,
        284.15228781959974,
        559.7912868090336,
    ],
    [
        -118.95730453039127,
        136.9450368008916,
        215.57722234002435,
        264.8272602000001,
        282.6142701286801,
        517.2989301116926,
    ],
    [-56.75333551231186, 51.5291141410212, 105.16719751798351, 188.5302086735096, 293.6531478552166, 580.0076459334668],
]


def frame(xyz, cell, numbers):
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    if cell is not None:
        f.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    b = molpy.Block()
    for key, col in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        b.insert(key, col.copy())
    if numbers is not None:
        b.insert("atomic_number", np.asarray(numbers, dtype=np.uint32))
    f["atoms"] = b
    return f


def bond(h, i, j, springs):
    for d, k in enumerate(springs):
        a, b = 3 * i + d, 3 * j + d
        h[a, a] += k
        h[b, b] += k
        h[a, b] -= k
        h[b, a] -= k


def test_signed_chain():
    copies, axis = 2, 2
    repeats = [1, 1, 1]
    repeats[axis] = copies
    direction = np.eye(3)[axis]
    numbers = [6, 14]
    cell = np.eye(3) * 4
    xyz = np.outer(np.arange(2 * copies) * 2, direction)
    unit = frame(xyz[:2], cell, numbers)
    repeated = frame(xyz, cell * repeats, numbers * copies)
    # Two repeats fold both neighbours onto one partner. Use logical
    # array indexing even when both strides are negative and non-unit.
    h = np.zeros((12 * copies, 12 * copies))[::-2, ::-2]
    for i in range(2 * copies):
        bond(h, i, (i + 1) % (2 * copies), [p[i % 2] for p in PAIRS])
    original = h.copy()
    h.setflags(write=False)
    path = atv.vibration.PhononDispersion()
    points = np.outer(Q, direction)
    path.set_qfrac(points.tolist())
    result = path.compute_from_cartesian(unit, repeated, h, *repeats, hessian_units=UNITS)
    assert isinstance(result, atv.vibration.PhononDispersionResult)
    assert (result.n_atoms_unit, result.n_branches) == (2, 6)
    assert [result.na, result.nb, result.nc] == repeats
    np.testing.assert_array_equal(result.qfrac, points)
    path.set_qfrac([])
    result.frequencies_cm[:] = 0
    actual = result.frequencies_cm
    del path, result
    ref = np.array(ALTERNATING + [ALTERNATING[-1]] * 2)
    np.testing.assert_allclose(actual[ref != 0], ref[ref != 0], rtol=1e-8, atol=0)
    assert np.max((actual[ref == 0] / F) ** 2) <= 1e-12
    np.testing.assert_array_equal(h, original)
    for f, pos in ((unit, xyz[:2]), (repeated, xyz)):
        np.testing.assert_array_equal(np.column_stack([f["atoms"][k] for k in "xyz"]), pos)


# IUPAC 2013 standard atomic weights (u), doi:10.1515/pac-2015-0305.
def test_periodic_images_and_nonzero_gamma():
    z, mass = 19, 39.0983
    unit = frame([[0, 0, 0]], np.eye(3), [z])
    repeated = frame([[2, 0, 0], [-1, 0, 0]], np.diag([2.0, 1.0, 1.0]), [z, z])
    path = atv.vibration.PhononDispersion()
    path.set_qfrac([[0, 0, 0]])
    # Independent on-site curvature, no acoustic correction or projection.
    result = path.compute_from_cartesian(unit, repeated, -np.eye(6), 2, 1, 1, hessian_units=UNITS)
    np.testing.assert_allclose(result.frequencies_cm, [[-F / np.sqrt(mass)] * 3], rtol=1e-8, atol=0)


def test_array_and_repeat_contract():
    unit = frame([[0, 0, 0]], np.eye(3), [6])
    repeated = frame([[0, 0, 0], [1, 0, 0]], np.diag([2.0, 1.0, 1.0]), [6, 6])
    path = atv.vibration.PhononDispersion()
    compute = path.compute_from_cartesian
    h = np.eye(6)
    for q in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            path.set_qfrac([[0, q, 0]])
    for bad in (h.ravel(), h.astype(np.float32), h.astype(complex)):
        with pytest.raises(TypeError):
            compute(unit, repeated, bad, 2, 1, 1, hessian_units=UNITS)
    with pytest.raises(TypeError):
        compute(unit, repeated, h, 2, 1, 1)
    with pytest.raises(TypeError):
        compute(unit, repeated, h, 2, 1, 1, UNITS)
    with pytest.raises(ValueError, match="hessian_units"):
        compute(unit, repeated, h, 2, 1, 1, hessian_units="Hartree/Bohr^2")
    for repeats in ((1, 2, 1), (1, 1, 1), (0, 1, 1), (1, -1, 1), (65536, 65536, 1), (600000000, 1, 1)):
        with pytest.raises(ValueError, match=r"PhononDispersion|repeated atoms"):
            compute(unit, repeated, h, *repeats, hessian_units=UNITS)
    for bad in (h[:3], h[:, :3], h[:3, :3]):
        with pytest.raises(ValueError, match="Cartesian Hessian"):
            compute(unit, repeated, bad, 2, 1, 1, hessian_units=UNITS)
    for i, j, v in ((0, 0, np.nan), (5, 5, np.inf), (3, 4, 0.1), (5, 5, 1.1)):
        bad = h.copy()
        bad[i, j] = v
        with pytest.raises(ValueError, match="Hessian"):
            compute(unit, repeated, bad, 2, 1, 1, hessian_units=UNITS)


def test_frame_contract():
    cell = np.eye(3)
    xyz = np.outer(np.arange(4) / 2, [1, 0, 0])
    numbers = [6, 14, 6, 14]
    unit = frame(xyz[:2], cell, numbers[:2])
    lattice = cell * [2, 1, 1]
    repeated = frame(xyz, lattice, numbers)
    compute = atv.vibration.PhononDispersion().compute_from_cartesian
    for bad in (
        frame(xyz[:2], None, numbers[:2]),
        frame(xyz[:2], cell, None),
        frame(xyz[:2] + np.nan, cell, numbers[:2]),
    ):
        with pytest.raises(ValueError, match="PhononDispersion"):
            compute(bad, repeated, np.eye(12), 2, 1, 1, hessian_units=UNITS)
    for bad in (
        frame(xyz, None, numbers),
        frame(xyz, lattice, None),
        frame(xyz, lattice, [6] * 4),
        frame(xyz[[1, 0, 2, 3]], lattice, [14, 6, 6, 14]),
        frame(xyz[[2, 3, 0, 1]], lattice, numbers),
        frame(xyz + np.inf, lattice, numbers),
    ):
        with pytest.raises(ValueError, match="PhononDispersion"):
            compute(unit, bad, np.eye(12), 2, 1, 1, hessian_units=UNITS)
    with pytest.raises(ValueError, match=r"unsupported atomic number Z=43\b"):
        compute(
            frame(xyz[:2], cell, [6, 43]), frame(xyz, lattice, [6, 43] * 2), np.eye(12), 2, 1, 1, hessian_units=UNITS
        )
