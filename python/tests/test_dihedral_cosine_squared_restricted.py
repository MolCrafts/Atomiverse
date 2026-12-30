"""Restricted torsions through the public Frame interface."""

import gc
from math import radians

import atomiverse as atv
import molpy
import numpy as np
import pytest


def test_run_torsions():
    # LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic 12 x 13 x 14,
    # pair_style zero 4, dihedral_style cosine/squared/restricted. Consecutive
    # quadruplets with (type, K, degrees) = (1, 2, 120), (2, 0.7, 37).
    # run 0, thermo_modify norm no. pe = edihed, gather_atoms f in tag order,
    # volume * compute pressure NULL dihedral (xx yy zz xy xz yz).
    xyz = [[11.125, 4.5, 3.25], [11.75, 5, 4], [0.25, 6, 4.25], [0.875, 5.75, 5.375], [1.5, 6.875, 5.625]]
    energy = 1683.6469708206012
    forces = [
        [87946.05209535337, -30781.118233373505, -52767.63125721086],
        [-120093.06293742481, 42307.77864683652, 70955.01128750212],
        [-13258.704159059675, 3696.0687151727634, 10420.845887812426],
        [25773.89295970555, -7139.037699813549, -15905.282244240127],
        [19631.822041425563, -8083.691428822232, -12702.943673863556],
    ]
    stress = [
        1755.6835130377876,
        -1424.571872042332,
        -331.1116409972019,
        -1091.6441592843257,
        -1933.4014743683656,
        1057.6804447435916,
    ]
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12, 13, 14])
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("mass", np.ones(5))
    atoms.insert("tag", np.arange(7, 22, 3, dtype=np.int32))
    frame["atoms"] = atoms
    torsions = molpy.Block()
    for i, axis in enumerate("ijkl"):
        torsions.insert("atom" + axis, np.arange(i, i + 2, dtype=np.uint32))
    torsions.insert("type_id", np.arange(2, dtype=np.uint32))
    frame["dihedrals"] = torsions
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.dihedral.CosineSquaredRestricted(K=[2, 0.7], phi0=[radians(120), radians(37)]))
    gc.collect()
    driver.run(frame)
    got = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    for key in ("energy", "energy_dihedral"):
        np.testing.assert_allclose(frame.meta[key], energy, rtol=1e-8, atol=0)
    np.testing.assert_allclose(got[np.argsort(frame["atoms"]["tag"])], forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], stress, rtol=1e-8, atol=0)


def test_coefficients_are_read_only():
    term = atv.potentials.dihedral.CosineSquaredRestricted([2], [0.7])
    for key, value in (("K", 2), ("phi0", 0.7)):
        getattr(term, key)[0] = 99
        assert getattr(term, key) == [value]
        with pytest.raises(AttributeError):
            setattr(term, key, [99])
