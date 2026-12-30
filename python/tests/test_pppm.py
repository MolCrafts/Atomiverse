"""Public PPPM mesh selection and charge threshold."""

import math

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_KSPACE")

import atomiverse as atv
from atomiverse.longrange import CoulLong, KSpacePPPM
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


def test_from_accuracy_resolves_fixed_mesh(ions):
    p = KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, units="lj", order=5, alpha=0.62, mesh=(20, 21, 22))
    assert (p.order, p.alpha, tuple(p.mesh)) == (5, 0.62, (20, 24, 24))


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
    "style,fixed_alpha,fixed_mesh,alpha,mesh,estimate,source,threshold",
    [
        ("real", None, None, 0.5065824670871142, (24, 24, 25), 0.0010653698079131618, None, None),
        ("metal", 0.4, (20, 21, 22), 0.4, (20, 24, 24), 0.0010590296798638293, "micro", -1.0),
    ],
)
def test_absolute_force_selection(four_ions, style, fixed_alpha, fixed_mesh, alpha, mesh, estimate, source, threshold):
    four_ions.meta["units_style"] = style
    # Micro changes the length and the charge scale.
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


@pytest.mark.parametrize("alpha", [np.inf, 1e30])
def test_from_accuracy_rejects_unusable_split(ions, alpha):
    with pytest.raises(ValueError, match=r"alpha|grid"):
        KSpacePPPM.from_accuracy(ions, cutoff=3.4, absolute_force=1e-4, alpha=alpha, units="lj")


@pytest.mark.parametrize("target", [0.0, 1.0e5])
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


@pytest.mark.parametrize("mesh", [(20, 0, 22), (2**31 - 1, 20, 22)])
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


def test_rejects_nonfinite_charge_threshold(ions):
    with pytest.raises(ValueError, match="charge_threshold"):
        KSpacePPPM(0.9, charge_threshold=np.nan)
    with pytest.raises(ValueError, match="charge_threshold"):
        KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, units="lj", charge_threshold=np.nan)


def test_from_accuracy_uses_all_charges(ions):
    dense = KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, units="lj")
    sparse = KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, units="lj", charge_threshold=-1.0)
    assert (sparse.alpha, sparse.mesh, sparse.order) == (dense.alpha, dense.mesh, dense.order)
    assert sparse.charge_threshold == 1.0
    assert KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, 6, None, None, "lj", -1.0).charge_threshold == 1.0
    assert dense.charge_threshold is None
    with pytest.raises(AttributeError):
        sparse.charge_threshold = 0.0


def test_evaluate_charge_subset():
    # LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic cube of edge 16.
    # coul/long 1.0, table 0, pppm/cg 1e-5 0.125, mesh 24^3, order 5, gewald 0.9,
    # diff ik, thermo_modify norm no, run 0: global elong, then f by tag.
    xyz = np.array(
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
    q = np.array([0.125, 1, -0.125, -0.75, -0.0625, 0, -0.1875])
    elong = -0.12082456315561152
    expected = np.zeros((7, 3))
    expected[1] = [-0.0010066701844612495, -0.0011356243100352087, 0.001291687424127438]
    expected[3] = [-0.0012995437747688199, 0.0002917864261969687, -0.00009657681208514042]
    expected[6] = [0.002306213959230047, 0.0008438378838382591, -0.0011951106120423256]

    rows = np.array([4, 1, 5, 2, 6, 0, 3])
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(16.0)
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz[rows].T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("mass", np.ones(7))
    atoms.insert("type_id", np.zeros(7, dtype=np.uint64))
    atoms.insert("tag", (rows + 1).astype(np.int32))
    atoms.insert("charge", q[rows])
    frame["atoms"] = atoms

    mesh = KSpacePPPM(0.9, mesh=(24, 24, 24), order=5, charge_threshold=-0.125)
    assert mesh.charge_threshold == 0.125
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(NeighborList(1.0, 0.3))
    driver.set_evaluator(CoulLong(0.9, 1.0))
    driver.set_evaluator(mesh)
    driver.run(frame)
    result = frame["atoms"]
    force = np.column_stack([result["f" + k] for k in "xyz"])[np.argsort(result["tag"])]

    # Convert only the mesh numerator from the reference's rounded 4π.
    ratio = 4 * math.pi / 12.5663706
    corr = -0.9 * (q @ q) / math.sqrt(math.pi) - math.pi * q.sum() ** 2 / (2 * 0.9**2 * 16**3)
    assert frame.meta["energy"] == pytest.approx((elong - corr) * ratio + corr, rel=1e-8, abs=0)
    expected *= ratio
    np.testing.assert_allclose(force[expected != 0], expected[expected != 0], rtol=1e-8, atol=0)
    np.testing.assert_allclose(force[expected == 0], 0, rtol=0, atol=1e-12)
