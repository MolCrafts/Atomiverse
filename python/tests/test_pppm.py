"""Public PPPM mesh selection and reuse in a changing cell."""

import math

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_KSPACE", "ATV_BUILD_MD")

import atomiverse as atv
from atomiverse.longrange import CoulLong, KSpacePPPM
from atomiverse.md import MD
from atomiverse.neighbor import NeighborList


@pytest.fixture
def ions():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.from_lengths_tilts([12, 13, 14], [2.1, -1.7, 1.3])
    atoms = molpy.Block()
    for key, coords in zip("xyz", ([2.0, 7.0], [3.0, 6.0], [4.0, 9.0]), strict=True):
        atoms.insert(key, np.array(coords))
        atoms.insert("v" + key, np.zeros(2))
    atoms.insert("mass", np.ones(2))
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
    atoms.insert("charge", np.array([1.0, -1.0]))
    frame["atoms"] = atoms
    return frame


@pytest.mark.parametrize(
    "requested, resolved",
    [
        ((20, 21, 22), (20, 24, 24)),
        ((5, 5, 5), (6, 6, 6)),
    ],
)
def test_from_accuracy_resolves_fixed_mesh(ions, requested, resolved):
    p = KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, units="lj", order=5, alpha=0.62, mesh=requested)
    assert (p.order, p.alpha, tuple(p.mesh)) == (5, 0.62, resolved)


def test_deform_continues_with_selected_grid(ions):
    p = KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, order=5, units="lj")
    energies = []
    for chunks in ((2,), (1, 1, 0)):
        frame = ions.copy()
        md = MD(device="cpu", dt=0.001, units="lj")
        md.set_neighbor(NeighborList(3.4, 0.3))
        md.set_evaluator(CoulLong(p.alpha, 3.4))
        md.set_evaluator(p)
        md.set_deform("erate", 1.0, 0.001, axis=0)
        for steps in chunks:
            md.run(frame, steps)
        np.testing.assert_allclose(frame.box.matrix[0], np.array([12, 2.1, -1.7]) * 1.002, rtol=1e-12)
        energies.append(frame.meta["energy"])
    assert energies[1] == pytest.approx(energies[0], rel=1e-12, abs=0)


# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic cube of edge 16.
# Fresh run 0 for each charge vector. coul/long 1.0, table 0, pppm/cg 1e-5 0.125
# (threshold 0 for "all"), mesh 24^3, order 5, gewald 0.9, diff ik, thermo_modify norm no.
# Each row gives charges, global elong, then nonzero fx, fy, fz by tag. A single
# assigned site has zero force by antisymmetry of the ik kernel.
_XYZ = np.array(
    [
        [1.1, 1.6, 1.3],
        [2.3, 2.1, 2],
        [6.4, 4.6, 3.3],
        [10.1, 10.6, 8.2],
        [4.7, 10.2, 13.1],
        [12, 4.3, 13.7],
        [14, 11, 2],
    ]
)
_MESH = {
    "neutral": (
        [0.125, 1, -0.125, -0.75, -0.0625, 0, -0.1875],
        -0.12082456315561152,
        {
            2: [-0.0010066701844612495, -0.0011356243100352087, 0.001291687424127438],
            4: [-0.0012995437747688199, 0.0002917864261969687, -0.00009657681208514042],
            7: [0.002306213959230047, 0.0008438378838382591, -0.0011951106120423256],
        },
    ),
    "changed": (
        [-0.375, 1, 0.125, -0.75, 0.25, 0, -0.125],
        -0.3241278348870855,
        {
            1: [0.09602479735350336, 0.03972574580200283, 0.05489380637295317],
            2: [-0.09592321754995788, -0.03993422417931321, -0.05318190001711072],
            4: [-0.002156684043487683, -0.0000524845223580288, 0.0006966676653913623],
            5: [0.0020551042399421845, 0.00026096289966841144, -0.0024085740212337527],
        },
    ),
    "empty": ([0.125, -0.0625, 0, -0.125, 0.125, 0, 0], -0.025787076478004718, {}),
    "one": ([0, 0, 0, 0.75, 0, 0, 0], -0.04974952620743092, {}),
    "zero": ([0, 0, 0, 0, 0, 0, 0], 0, {}),
    "all": (
        [0.125, 1, -0.125, -0.75, -0.0625, 0, -0.1875],
        -0.05095709571057516,
        {
            1: [-0.03178903888795618, -0.013346396771501262, -0.018329282874306498],
            2: [0.03457238641459483, 0.014339514013062065, 0.020760138334270095],
            3: [-0.004260713293303427, -0.00300183425448345, -0.001720465126533977],
            4: [-0.00035336128869093694, 0.0008738664663107897, -0.00014500612683630398],
            5: [-0.0006097649643245791, 0.000015086296287457308, 0.0006340074236548175],
            7: [0.002440492019680293, 0.0011197642503244201, -0.0011993916302481342],
        },
    ),
    "just-above": (
        [0.1250009536743164, 1, -0.1250009536743164, -0.75, -0.0625, 0, -0.1875],
        -0.0535561392381515,
        {
            1: [-0.03182163412410221, -0.013332850054358454, -0.01829428927257676],
            2: [0.03438211597702228, 0.01435851600198784, 0.021053240347621405],
            3: [-0.004280460969658606, -0.002960419816290107, -0.001757865765476167],
            4: [-0.0007736553767571609, 0.0008306879237971445, 0.0002695860671468016],
            7: [0.0024936344934956937, 0.0011040659448635854, -0.0012706713767152704],
        },
    ),
}


@pytest.mark.parametrize("threshold", [np.nan, np.inf, -np.inf])
def test_rejects_nonfinite_charge_threshold(ions, threshold):
    with pytest.raises(ValueError, match="charge_threshold"):
        KSpacePPPM(0.9, charge_threshold=threshold)
    with pytest.raises(ValueError, match="charge_threshold"):
        KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, units="lj", charge_threshold=threshold)


def test_from_accuracy_uses_all_charges(ions):
    dense = KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, units="lj")
    sparse = KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, units="lj", charge_threshold=-1.0)
    assert (sparse.alpha, sparse.mesh, sparse.order) == (dense.alpha, dense.mesh, dense.order)
    assert sparse.charge_threshold == 1.0
    assert dense.charge_threshold is None
    with pytest.raises(AttributeError):
        sparse.charge_threshold = 0.0


@pytest.mark.parametrize("cutoff", [1.0, 3.5])
@pytest.mark.parametrize("threshold", [-0.125, 0.0, None])
@pytest.mark.parametrize("rows", [np.arange(7), np.array([4, 1, 5, 2, 6, 0, 3])])
def test_evaluate_charge_subset(cutoff, threshold, rows):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(16.0)
    atoms = molpy.Block()
    for key, values in zip("xyz", _XYZ[rows].T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("mass", np.ones(7))
    atoms.insert("type_id", np.zeros(7, dtype=np.uint64))
    atoms.insert("tag", (rows + 1).astype(np.int32))
    atoms.insert("charge", np.zeros(7))
    frame["atoms"] = atoms

    mesh = KSpacePPPM(0.9, mesh=(24, 24, 24), order=5, charge_threshold=threshold)
    assert mesh.charge_threshold == (None if threshold is None else abs(threshold))
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(NeighborList(cutoff, 0.3))
    driver.set_evaluator(CoulLong(0.9, cutoff))
    driver.set_evaluator(mesh)
    cases = ["neutral", "changed", "neutral", "empty", "one", "zero", "just-above"] if threshold else ["all"]
    for case in cases:
        charges, elong, by_tag = _MESH[case]
        q = np.array(charges, dtype=float)
        frame["atoms"]["charge"][:] = q[np.asarray(frame["atoms"]["tag"]) - 1]
        driver.run(frame)
        result = frame["atoms"]
        order = np.argsort(result["tag"])
        np.testing.assert_array_equal(result["charge"][order], q)
        force = np.column_stack([result["f" + k] for k in "xyz"])[order]

        # Convert only the mesh numerator from the reference's rounded 4π.
        ratio = 4 * math.pi / 12.5663706
        corr = -0.9 * (q @ q) / math.sqrt(math.pi) - math.pi * q.sum() ** 2 / (2 * 0.9**2 * 16**3)
        energy = (elong - corr) * ratio + corr
        expected = np.zeros((7, 3))
        for tag, vector in by_tag.items():
            expected[tag - 1] = np.array(vector) * ratio
        if cutoff == 3.5:
            # Only tags 1 and 2 interact. Use the exact screened Coulomb law.
            delta = _XYZ[0] - _XYZ[1]
            r = np.linalg.norm(delta)
            u = 0.9 * r
            energy += q[0] * q[1] * math.erfc(u) / r
            pair = q[0] * q[1] * (math.erfc(u) + 2 * u * math.exp(-u * u) / math.sqrt(math.pi)) * delta / r**3
            expected[0] += pair
            expected[1] -= pair
        assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=0 if energy else 1e-12)
        np.testing.assert_allclose(force[expected != 0], expected[expected != 0], rtol=1e-8, atol=0)
        np.testing.assert_allclose(force[expected == 0], 0, rtol=0, atol=1e-12)
