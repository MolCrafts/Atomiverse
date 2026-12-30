"""Closed form for a torsion about +x, translated by (5, 5, 5) Å."""

from math import atan2

import molpy
import numpy as np


def torsion_frame(t):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
    atoms.insert("mass", np.ones(4))
    for axis, column in zip("xyz", [[5, 5, 6, 6], [6, 5, 5, 4], [5, 5, 5, 5 + t]], strict=True):
        atoms.insert(axis, np.array(column, float))
        atoms.insert("v" + axis, np.zeros(4))
    frame["atoms"] = atoms
    return frame


def check_torsion(frame, bias, t, energy, scale):
    # Endpoint azimuth derivatives about x. Their projections coincide
    # with the two axis atoms, which take the opposite gradients.
    q = 1 + t * t
    gradient = np.array([[0, 0, -1], [0, 0, 1], [0, t / q, 1 / q], [0, -t / q, -1 / q]])
    # Sum of r_a F_b about the second atom in xx,yy,zz,xy,xz,yz order.
    virial = scale * np.array([0, t, -t, 0, 0, -t * t]) / q
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    actual = np.r_[bias.last_cv(), bias.last_bias_energy(), frame.meta["energy"], forces.ravel(), frame.meta["stress"]]
    expected = np.r_[atan2(t, -1), energy, energy, scale * gradient.ravel(), virial]
    tolerance = np.where(expected == 0, 1e-10, 1e-8 * abs(expected))
    assert np.all(abs(actual - expected) <= tolerance), (actual, expected)
