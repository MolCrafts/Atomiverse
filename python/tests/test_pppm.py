"""Public PPPM mesh selection and reuse in a changing cell."""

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
def test_absolute_force_selection(four_ions, style, fixed_alpha, fixed_mesh, alpha, mesh, estimate, source):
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
        return_estimate=True,
    )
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
        KSpacePPPM.from_accuracy(ions, None, 3.4, 5, None, None, "lj", 1e-4)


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
