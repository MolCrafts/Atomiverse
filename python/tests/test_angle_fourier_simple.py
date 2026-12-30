"""Real-order bending through the two local Python drivers."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units metal, molecular, periodic
# cube 20 Å, mass 1, pair_style zero 6. Run 0 with thermo_modify norm no.
# Each row starts with fourier/simple pe and eangle for the (K,C,n) below.
# Then pe, eangle, compute pressure NULL angle * vol/nktv2p in xx yy zz xy xz yz
# order, and gather_atoms("f") in ID order (unused columns padded with zeros).
# The second style is lepton no_offset, coeff 0 "K*(1+C*cos(n*theta))",
# except bulk (cosine/periodic 25 1 5), near pi (cosine/periodic 16 1 4)
# and the low and constant controls (fourier/simple).
# AngleFourierSimple::compute in EXTRA-MOLECULE/angle_fourier_simple.cpp
# uses the endpoint expansion throughout the interior in this release.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_fourier_simple.npy")
_U = (-1, 2, 2)
_V = (1.75, -1.25, 0.375)
_W = (0.875, 1.75, 1.5)
_P = (0.5, 19.25, 0.5)
_Q = (10.25, 10.5, 10.75)
_CASES = [
    [(_P, _U, _V, 2.25, -0.375, 3), (_Q, (1.5, -0.75, 1.25), _W, 0.875, 1.25, 4)],
    [(_P, _U, _V, 1.75, -0.625, 9)],
    [(_P, _U, _W, 1.5, 0.75, 3.5)],
    [(_P, _U, _V, 2, 1, 5)],
    [(_P, _U, -np.array(_U) + np.array([-2, 1, -2]) / 2048, 2, -1, 4)],
    [(_P, _U, _V, 2, 0.5, 1), (_Q, _U, _W, 0.75, -0.25, 2)],
    [(_P, _U, _V, 1.75, 0, 7)],
]


@pytest.mark.parametrize("md", [False, True])
@pytest.mark.parametrize(
    "index", range(len(_CASES)), ids=["mixed", "high", "real", "bulk", "near-pi", "low", "constant"]
)
@pytest.mark.parametrize("copies", [1, 9])
def test_run_matches_periodic_bends(index, md, copies):
    # Independent triples exercise the scalar tail and batches of uniform or mixed types.
    rows = _CASES[index]
    xyz = np.vstack([np.array([u, (0, 0, 0), v]) + p for p, u, v, *_ in rows * copies]) % 20
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for j, key in enumerate("xyz"):
        atoms.insert(key, xyz[:, j].copy())
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    atoms.insert("mass", np.ones(len(xyz)))
    frame["atoms"] = atoms
    angles = molpy.Block()
    triples = np.arange(len(rows) * copies, dtype=np.uint64)
    for j, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, 3 * triples + j)
    angles.insert("type_id", triples % len(rows))
    frame["angles"] = angles

    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="metal")
    k, c, n = zip(*(row[3:] for row in rows), strict=True)
    driver.set_evaluator(atv.potentials.angle.FourierSimple(K=k, C=c, n=n))
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
        driver.run(frame, 0)
    else:
        driver.run(frame)

    energy = [frame.meta["energy"], frame.meta["energy_angle"]]
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    actual = np.r_[energy, energy, frame.meta["stress"], forces.ravel()]
    pin = _PINS[index]
    expected = np.r_[copies * pin[:10], np.tile(pin[10 : 10 + 9 * len(rows)], copies)]
    np.testing.assert_array_equal(actual[expected == 0], 0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)


def test_rows_preserve_signed_coefficients():
    term = atv.potentials.angle.FourierSimple(K=[-2], C=[-0.25], n=[-3.5])
    np.testing.assert_array_equal(term.rows, [[-2, -0.25, -3.5]])
    with pytest.raises(AttributeError):
        term.rows = []
