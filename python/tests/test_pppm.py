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


@pytest.fixture
def four_ions():
    frame = molpy.Frame()
    frame.box = molpy.Box.ortho([16.0, 17.0, 18.0])
    atoms = molpy.Block()
    xyz = np.array([[2.0, 3.0, 4.0], [4.4, 5.2, 5.1], [9.0, 10.0, 8.0], [11.3, 8.4, 9.7]])
    for key, coords in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, coords.copy())
    atoms.insert("mass", np.ones(4))
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
    atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
    atoms.insert("charge", np.array([1.0, -1.0, 1.0, -1.0]))
    frame["atoms"] = atoms
    return frame


# LAMMPS 20250722 (2025.7.22.4.0), one rank, four_ions, coul/long 6,
# table 0, pppm 1e-2, diff ik order 5 force 0.001, listed gewald and mesh.
# dielectric = native qqr2e / C, C from CODATA 2018 in each unit style.
# Read g_ewald, n{x,y,z}_pppm and final_accuracy() after run 0.
@pytest.mark.parametrize(
    "style,fixed_alpha,fixed_mesh,alpha,mesh,estimate",
    [
        ("real", None, None, 0.5065824670871142, (24, 24, 25), 0.0010653698079131618),
        ("real", None, (20, 21, 22), 0.49491526666751945, (20, 24, 24), 0.001617115671146759),
        ("real", 0.4, None, 0.4, (20, 20, 20), 0.024426160083655918),
        ("real", 0.4, (20, 21, 22), 0.4, (20, 24, 24), 0.024421804586545),
        ("metal", None, None, 0.4267029228804522, (12, 15, 15), 0.0006741266919886291),
        ("metal", None, (20, 21, 22), 0.49415103010472744, (20, 24, 24), 0.00007075009015442222),
        ("metal", 0.4, None, 0.4, (12, 15, 15), 0.00109866238964445),
        ("metal", 0.4, (20, 21, 22), 0.4, (20, 24, 24), 0.0010590296798638293),
    ],
)
@pytest.mark.parametrize("source", [None, "nano", "micro"])
@pytest.mark.parametrize("threshold", [None, -1.0])
def test_absolute_force_selection(four_ions, style, fixed_alpha, fixed_mesh, alpha, mesh, estimate, source, threshold):
    four_ions.meta["units_style"] = style
    # Nano changes the length scale. Micro also changes the charge scale.
    frame = atv.units.convert(four_ions, source) if source else four_ions
    p, error = KSpacePPPM.from_accuracy(
        frame,
        cutoff=6.0,
        absolute_force=1e-3,
        order=5,
        units=style,
        alpha=fixed_alpha,
        mesh=fixed_mesh,
        charge_threshold=threshold,
        return_estimate=True,
    )
    assert p.charge_threshold == (None if threshold is None else abs(threshold))
    assert (p.order, tuple(p.mesh)) == (5, mesh)
    assert p.alpha == pytest.approx(alpha, rel=1e-8, abs=0)
    assert error == pytest.approx(estimate, rel=1e-8, abs=0)
    assert frame.meta["units_style"] == (source or style)


# Same LAMMPS 20250722 input and automatic split as above. For analytic
# erfc and full-precision 4π, replay the selected mesh and alpha with
# coul/long 0.5 (no neighbors), lepton ±C erfc(alpha*r)/r to 6 Å,
# dielectric scaled by d = 12.5663706/(4π). Read pe + 4 C alpha
# (1/d - 1)/sqrt(pi) to restore the self term, and gather f by tag.
@pytest.mark.parametrize(
    "style,energy,forces",
    [
        (
            "real",
            -205.64548027419465,
            [
                17.79288740664447,
                17.728985942545012,
                8.943400046497178,
                -17.032356330593178,
                -15.681540865705017,
                -8.538220767189033,
                18.591040281150793,
                -17.07666228892629,
                14.605646957456443,
                -19.35157135720208,
                15.029217212086294,
                -15.010826236764593,
            ],
        ),
        (
            "metal",
            -8.922597264141752,
            [
                0.7725663087750949,
                0.7690958015930472,
                0.3878698867076455,
                -0.739626430108217,
                -0.6803476045632897,
                -0.3703263222139693,
                0.807261366814827,
                -0.7404570041692138,
                0.6338451147229277,
                -0.8402012454817052,
                0.6517088071394569,
                -0.6513886792166045,
            ],
        ),
    ],
)
def test_absolute_force_evaluate(four_ions, style, energy, forces):
    four_ions.meta["units_style"] = style
    p = atv.longrange.KSpacePPPM.from_accuracy(four_ions, cutoff=6.0, absolute_force=1e-3, order=5, units=style)
    driver = atv.Evaluate(device="cpu", units=style)
    driver.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
    driver.set_evaluator(atv.longrange.CoulLong(p.alpha, 6.0))
    driver.set_evaluator(p)
    driver.run(four_ions)
    assert four_ions.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=0)
    atoms = four_ions["atoms"]
    actual = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    np.testing.assert_allclose(actual.ravel(), forces, rtol=1e-8, atol=0)


@pytest.mark.parametrize("alpha", [np.inf, np.nan, 1e30])
def test_from_accuracy_rejects_unusable_split(ions, alpha):
    with pytest.raises(ValueError, match=r"alpha|grid"):
        KSpacePPPM.from_accuracy(ions, cutoff=3.4, absolute_force=1e-4, alpha=alpha, units="lj")


@pytest.mark.parametrize("target", [0.0, -1.0, np.inf, np.nan, 1.0e5])
def test_absolute_force_rejects_invalid_target(ions, target):
    with pytest.raises(ValueError, match=r"accuracy|alpha"):
        KSpacePPPM.from_accuracy(ions, cutoff=3.4, absolute_force=target, units="lj")


def test_from_accuracy_requires_one_target_and_cutoff(ions):
    with pytest.raises(ValueError, match="exactly one"):
        KSpacePPPM.from_accuracy(ions, cutoff=3.4)
    with pytest.raises(ValueError, match="exactly one"):
        KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, absolute_force=1e-4)
    with pytest.raises(TypeError, match="cutoff"):
        KSpacePPPM.from_accuracy(ions, absolute_force=1e-4)
    with pytest.raises(TypeError):
        KSpacePPPM.from_accuracy(ions, None, 3.4, 5, None, None, "lj", None, 1e-4)


def test_absolute_force_can_exceed_one(ions):
    p, estimate = KSpacePPPM.from_accuracy(ions, cutoff=3.4, absolute_force=2.0, units="lj", return_estimate=True)
    assert p.alpha > 0 and np.isfinite(estimate)
    fixed = KSpacePPPM.from_accuracy(ions, cutoff=3.4, absolute_force=1e5, units="lj", alpha=0.4)
    assert fixed.alpha == 0.4
    with pytest.raises(ValueError, match="relative"):
        KSpacePPPM.from_accuracy(ions, 2.0, 3.4, units="lj")


@pytest.mark.parametrize("mesh", [(20, 0, 22), (-1, 20, 22), (2**31 - 1, 20, 22)])
def test_absolute_force_rejects_invalid_mesh(ions, mesh):
    with pytest.raises(ValueError, match=r"mesh|grid"):
        KSpacePPPM.from_accuracy(ions, cutoff=3.4, absolute_force=1e-4, mesh=mesh, units="lj")


def test_absolute_force_uncharged_needs_fixed_alpha(ions):
    ions["atoms"]["charge"] = np.zeros(2)
    with pytest.raises(ValueError, match="uncharged"):
        KSpacePPPM.from_accuracy(ions, cutoff=3.4, absolute_force=1e-4, units="lj")
    p, estimate = KSpacePPPM.from_accuracy(
        ions, cutoff=3.4, absolute_force=1e-4, alpha=0.4, units="lj", return_estimate=True
    )
    assert p.alpha == 0.4 and estimate == 0.0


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
    assert KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, 6, None, None, "lj", -1.0).charge_threshold == 1.0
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
