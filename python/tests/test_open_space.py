"""Methods for a molecule in open space keep it whole when a pair list wraps its atoms into the cell."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import built, needs
from _precision import tolerance
from atomiverse._binding import _cpp

BOX = 30.0
WATER = np.array([[0, 0, 0], [0.7572, 0.586, 0], [-0.7572, 0.586, 0]])


def _water(center):
    frame = molpy.Frame()
    atoms = molpy.Block()
    for column, k in zip((WATER + center).T, "xyz", strict=True):
        atoms.insert(k, column.copy())
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint64))
    atoms.insert("type_id", np.array([0, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
    atoms.insert("charge", np.array([-0.8, 0.4, 0.4]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(BOX)
    frame.meta["units_style"] = "metal"
    return frame


_HF, _SQM = needs("ATV_BUILD_HF"), needs("ATV_BUILD_SEMIEMPIRICAL")
RADII, SCALES = [1.5, 1.2], [0.85, 0.85]


def _gb_cutoff(model):
    return model(RADII, SCALES, model.Mode.CutoffNonPeriodic, 5.0)


def _dftb(method, sk_set, boundary):
    sqm = atv.semiempirical
    term = getattr(sqm, method)(getattr(sqm.DftbSkSet, sk_set), boundary=getattr(sqm.DftbBoundary, boundary))
    if method == "DFTB3":
        term.set_hubbard_derivatives(sqm.k3obHubbardDerivsHa)
    return term


_HAS_NEIGHBOR = built("ATV_BUILD_POTENTIALS") and hasattr(getattr(_cpp, "_Evaluate", None), "set_neighbor")
if _HAS_NEIGHBOR:

    @pytest.mark.parametrize(
        "term",
        [
            pytest.param(lambda: atv.potentials.GbHct(RADII, SCALES), id="GbHct"),
            pytest.param(lambda: _gb_cutoff(atv.potentials.GbHct), id="GbHct-cutoff"),
            pytest.param(lambda: atv.potentials.GbObc1(RADII, SCALES), id="GbObc1"),
            pytest.param(lambda: atv.potentials.GbObc2(RADII, SCALES), id="GbObc2"),
            pytest.param(lambda: _gb_cutoff(atv.potentials.GbObc1), id="GbObc1-cutoff"),
            pytest.param(lambda: _gb_cutoff(atv.potentials.GbObc2), id="GbObc2-cutoff"),
            pytest.param(lambda: atv.scf.D3Zero(), id="D3Zero", marks=_HF),
            pytest.param(lambda: atv.scf.RHF("STO-3G"), id="RHF", marks=_HF),
            pytest.param(lambda: atv.scf.UHF("STO-3G", 5, 4, charge=1), id="UHF", marks=_HF),
            pytest.param(lambda: atv.scf.RKS("STO-3G", "PBE"), id="RKS", marks=_HF),
            pytest.param(lambda: atv.semiempirical.AM1(), id="AM1", marks=_SQM),
            pytest.param(lambda: atv.semiempirical.GFN0(), id="GFN0", marks=_SQM),
            pytest.param(lambda: atv.semiempirical.GFN1(), id="GFN1", marks=_SQM),
            pytest.param(lambda: atv.semiempirical.GFN2(), id="GFN2", marks=_SQM),
            pytest.param(lambda: atv.semiempirical.IPEA(), id="IPEA", marks=_SQM),
            pytest.param(lambda: atv.semiempirical.DFTB0(), id="DFTB0", marks=_SQM),
            pytest.param(lambda: atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio), id="DFTB2", marks=_SQM),
            pytest.param(lambda: _dftb("DFTB2", "mio", "cluster"), id="DFTB2-cluster", marks=_SQM),
            pytest.param(lambda: _dftb("DFTB2", "threeob", "cluster"), id="DFTB2-3ob", marks=_SQM),
            pytest.param(lambda: _dftb("DFTB3", "threeob", "cluster"), id="DFTB3-cluster", marks=_SQM),
            pytest.param(lambda: _dftb("DFTB3", "threeob", "lattice"), id="DFTB3", marks=_SQM),
        ],
    )
    def test_molecule_across_the_cell_face(term):
        results = []
        for x in (BOX / 2, 0.1):  # the second one has an atom at x < 0
            frame = _water([x, BOX / 2, BOX / 2])
            driver = atv.Evaluate(units="metal")
            driver.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
            driver.set_evaluator(atv.potentials.pair.LJCut(1e-9, 1.0, 6.0))
            driver.set_evaluator(term())
            driver.run(frame)
            atoms = frame["atoms"]
            results.append((frame.meta["energy"], np.column_stack([atoms["f" + k] for k in "xyz"])))
        assert abs(results[0][0]) > 1e-6
        assert results[1][0] == pytest.approx(results[0][0], abs=1e-7)
        np.testing.assert_allclose(results[1][1], results[0][1], atol=1e-6)


def _run(term, frame, device):
    """Energy [eV] and forces [eV/Å] of a term mounted on ``Evaluate``."""
    driver = atv.Evaluate(device=device, units="metal")
    if device == "cpu" and _HAS_NEIGHBOR and isinstance(term, (atv.potentials.GbObc1, atv.potentials.GbObc2)):
        driver.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
    driver.set_evaluator(term)
    driver.run(frame)
    atoms = frame["atoms"]
    return frame.meta["energy"], np.column_stack([atoms["f" + k] for k in "xyz"])


def _cuda(name, *flags):
    """Marks of a row that needs the CUDA class ``name``."""
    return [*(needs(f) for f in flags), pytest.mark.skipif(not hasattr(_cpp, name), reason="needs ATV_BUILD_CUDA")]


def _cuda_gb(name):
    from atomiverse.potentials import cuda

    return getattr(cuda, name)(RADII, SCALES)


def _d4(frame):
    method = atv.scf.D4()
    return method.calc_energy(frame) * 27.2, method.calc_forces(frame)


def _cuda_rhf(frame):
    method = atv.scf.CudaRHF("STO-3G")
    forces = method.calc_forces(frame)
    return frame.meta["energy"], forces


def _cuda_rks(frame):
    atv.scf.CudaRKS("STO-3G", "LSDA").calc_energy(frame)
    return frame.meta["energy"], np.zeros((3, 3))  # the method has no forces


@pytest.mark.parametrize(
    "run",
    [
        *(
            [
                pytest.param(lambda f: _run(atv.potentials.GbObc1(RADII, SCALES), f, "cpu"), id="GbObc1-cpu"),
                pytest.param(lambda f: _run(atv.potentials.GbObc2(RADII, SCALES), f, "cpu"), id="GbObc2-cpu"),
            ]
            if _HAS_NEIGHBOR
            else []
        ),
        pytest.param(lambda f: _run(atv.scf.D3Zero(), f, "cpu"), id="D3Zero-cpu", marks=_HF),
        pytest.param(_d4, id="D4-cpu", marks=_HF),
        pytest.param(lambda f: _run(atv.scf.RHF("STO-3G"), f, "cpu"), id="RHF-cpu", marks=_HF),
        pytest.param(lambda f: _run(atv.scf.UHF("STO-3G", 5, 4, charge=1), f, "cpu"), id="UHF-cpu", marks=_HF),
        pytest.param(lambda f: _run(atv.scf.RKS("STO-3G", "PBE"), f, "cpu"), id="RKS-cpu", marks=_HF),
        pytest.param(lambda f: _run(atv.semiempirical.AM1(), f, "cpu"), id="AM1-cpu", marks=_SQM),
        pytest.param(lambda f: _run(atv.semiempirical.GFN0(), f, "cpu"), id="GFN0-cpu", marks=_SQM),
        pytest.param(lambda f: _run(atv.semiempirical.GFN1(), f, "cpu"), id="GFN1-cpu", marks=_SQM),
        pytest.param(lambda f: _run(atv.semiempirical.GFN2(), f, "cpu"), id="GFN2-cpu", marks=_SQM),
        pytest.param(lambda f: _run(_dftb("DFTB2", "mio", "lattice"), f, "cpu"), id="DFTB2-cpu", marks=_SQM),
        pytest.param(lambda f: _run(_dftb("DFTB2", "mio", "cluster"), f, "cpu"), id="DFTB2-cluster-cpu", marks=_SQM),
        pytest.param(lambda f: _run(_dftb("DFTB3", "threeob", "cluster"), f, "cpu"), id="DFTB3-cpu", marks=_SQM),
        pytest.param(lambda f: _run(_cuda_gb("GbObc1"), f, "cuda"), id="GbObc1-cuda", marks=_cuda("_CudaGbObc1")),
        pytest.param(lambda f: _run(_cuda_gb("GbObc2"), f, "cuda"), id="GbObc2-cuda", marks=_cuda("_CudaGbObc2")),
        pytest.param(
            lambda f: _run(atv.semiempirical.GFN1(device="cuda"), f, "cuda"),
            id="GFN1-cuda",
            marks=_cuda("_CudaGFN1", "ATV_BUILD_SEMIEMPIRICAL"),
        ),
        pytest.param(_cuda_rhf, id="RHF-cuda", marks=_cuda("CudaRHF", "ATV_BUILD_HF")),
        pytest.param(_cuda_rks, id="RKS-cuda", marks=_cuda("CudaRKS", "ATV_BUILD_HF")),
    ],
)
@needs("ATV_BUILD_POTENTIALS")
def test_wrapped_input_with_image_flags(run, request):
    """A Frame as an MD run leaves it: atoms in the cell, their images counted."""
    whole = _water([0.1, BOX / 2, BOX / 2])
    wrapped = _water([0.1, BOX / 2, BOX / 2])
    atoms = wrapped["atoms"]
    x = np.array(atoms["x"])
    image = np.floor(x / BOX).astype(np.int32)
    assert image.tolist() == [0, 0, -1]
    torn = x - BOX * image
    atoms["x"] = torn
    atoms["ix"] = image
    atoms["iy"] = atoms["iz"] = np.zeros(3, dtype=np.int32)
    energy, forces = run(whole)
    got, got_forces = run(wrapped)
    assert abs(energy) > 1e-6
    # Single storage rounds the wrapped coordinate (up to BOX) and the energy
    # moves with a force below 5 eV/Å.
    device = request.node.callspec.id.rsplit("-", 1)[-1]
    assert got == pytest.approx(energy, abs=tolerance(device, 1e-7, 5 * BOX, "integration"))
    np.testing.assert_allclose(got_forces, forces, atol=1e-6)
    np.testing.assert_allclose(wrapped["atoms"]["x"], torn, atol=1e-6)


def _chain(box):
    """Four waters in a row, 12 Å long, with atoms in a cubic cell of ``box`` Å."""
    frame = molpy.Frame()
    atoms = molpy.Block()
    positions = np.concatenate([WATER + np.array([4.0 * i, 0, 0]) for i in range(4)]) + 1.0
    for column, k in zip(positions.T, "xyz", strict=True):
        atoms.insert(k, column.copy())
    atoms.insert("atomic_number", np.array([8, 1, 1] * 4, dtype=np.uint64))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008] * 4))
    atoms.insert("charge", np.zeros(12))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(box)
    frame.meta["units_style"] = "metal"
    return frame


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(lambda f: _run(atv.scf.RHF("STO-3G"), f, "cpu"), id="RHF-cpu", marks=_HF),
        pytest.param(lambda f: _run(atv.semiempirical.AM1(), f, "cpu"), id="AM1-cpu", marks=_SQM),
        pytest.param(lambda f: _run(atv.semiempirical.GFN2(), f, "cpu"), id="GFN2-cpu", marks=_SQM),
        pytest.param(_cuda_rhf, id="RHF-cuda", marks=_cuda("CudaRHF", "ATV_BUILD_HF")),
        pytest.param(_cuda_rks, id="RKS-cuda", marks=_cuda("CudaRKS", "ATV_BUILD_HF")),
    ],
)
def test_cluster_wider_than_half_the_cell(run):
    """The cell does not fold a cluster in open space onto itself."""
    energy, forces = run(_chain(200.0))
    got, got_forces = run(_chain(17.0))
    assert abs(energy) > 1e-6
    assert got == pytest.approx(energy, abs=1e-6)
    np.testing.assert_allclose(got_forces, forces, atol=1e-6)
