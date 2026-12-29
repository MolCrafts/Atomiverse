"""AM1-BCC's molecular input is read-only and charges follow graph atom order."""

from __future__ import annotations

import gc
from pathlib import Path

import atomiverse as atv
import molpy as mp
import numpy as np
import pytest
from _domains import skip_module_unless
from _precision import narrowed
from atomiverse._binding import _cpp

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")


def _tetrahedron(atomic_number: int, formal_charge: int = 0) -> mp.Atomistic:
    """The central atom is deliberately between hydrogen rows."""
    mol = mp.Atomistic()
    mol.props["source"] = "hand-drawn tetrahedron"
    h = 0.63 if atomic_number == 6 else 0.59
    sites = [
        (1, h, h, h),
        (1, -h, -h, h),
        (atomic_number, 0.0, 0.0, 0.0),
        (1, -h, h, -h),
        (1, h, -h, -h),
    ]
    atoms = [
        mol.add_atom(
            atomic_number=z,
            x=x,
            y=y,
            z=z_pos,
            label=f"site-{i}",
            type="keep-my-type",
            charge=0.125 * i,
            formal_charge=formal_charge if i == 2 else 0,
        )
        for i, (z, x, y, z_pos) in enumerate(sites)
    ]
    for i in (0, 1, 3, 4):
        mol.add_bond(atoms[2], atoms[i], bond_type=1, bond_number=1, label=f"bond-{i}")
    return mol


def _snapshot(mol: mp.Atomistic):
    return (
        dict(mol.props),
        [dict(atom) for atom in mol.atoms],
        [dict(bond) for bond in mol.bonds],
    )


@pytest.mark.parametrize("correction", ["bcc", "abcg2"])
def test_methane_charges_follow_graph_order_without_modifying_chemistry(correction):
    mol = _tetrahedron(6)
    before = _snapshot(mol)
    model = atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=0), correction=correction)

    charges = model.assign(mol)

    assert isinstance(charges, np.ndarray)
    assert charges.dtype == np.float64
    assert charges.shape == (5,)
    assert np.isfinite(charges).all()
    assert _snapshot(mol) == before
    assert charges[2] < 0.0
    assert np.all(charges[[0, 1, 3, 4]] > 0.0)
    # Tetrahedral methane has a single hydrogen equivalence class.
    np.testing.assert_allclose(charges[[0, 1, 3, 4]], charges[0], rtol=0, atol=1e-12)
    assert abs(float(charges.sum())) < 1e-10


@pytest.mark.parametrize("correction", ["bcc", "abcg2"])
def test_charged_graph_keeps_formal_and_existing_partial_charges(correction):
    mol = _tetrahedron(7, formal_charge=1)
    before = _snapshot(mol)
    model = atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=1, device="cpu"), correction=correction)

    charges = model.assign(mol)

    assert _snapshot(mol) == before
    assert np.isfinite(charges).all()
    assert abs(float(charges.sum()) - 1.0) < 1e-10
    np.testing.assert_allclose(charges[[0, 1, 3, 4]], charges[0], rtol=0, atol=1e-12)


def test_returned_charges_outlive_the_model_and_are_not_its_work_buffer():
    model = atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=0), correction="bcc")
    first = model.assign(_tetrahedron(6))
    saved = first.copy()
    second = model.assign(_tetrahedron(6))
    assert not np.shares_memory(first, second)
    first[0] = 123.0
    np.testing.assert_array_equal(second, saved)
    del model
    gc.collect()
    np.testing.assert_array_equal(second, saved)


def test_unknown_correction_is_refused():
    with pytest.raises(ValueError, match=r"correction|bcc|abcg2"):
        atv.semiempirical.AM1BCCCharges(correction="gaff2")


def test_frame_is_not_accepted_as_a_molecular_charge_input():
    model = atv.semiempirical.AM1BCCCharges(correction="bcc")
    with pytest.raises(TypeError, match=r"Atomistic|graph|molecule"):
        model.assign(_tetrahedron(6).to_frame())


def test_generic_graph_is_not_an_atomistic_charge_input():
    model = atv.semiempirical.AM1BCCCharges(correction="bcc")
    with pytest.raises(TypeError, match=r"Atomistic|graph|molecule"):
        model.assign(mp.MolGraph())


def test_missing_coordinates_are_refused_without_mutation():
    mol = mp.Atomistic()
    atoms = [mol.add_atom(atomic_number=1) for _ in range(2)]
    mol.add_bond(*atoms, bond_type=1, bond_number=1)
    before = _snapshot(mol)
    with pytest.raises(ValueError, match=r"coordinate|position|x"):
        atv.semiempirical.AM1BCCCharges(correction="bcc").assign(mol)
    assert _snapshot(mol) == before


def test_a_coordinate_missing_on_only_one_atom_is_not_replaced_by_zero():
    mol = mp.Atomistic()
    first = mol.add_atom(atomic_number=1, x=0.0, y=0.0, z=0.0)
    second = mol.add_atom(atomic_number=1, x=0.74, y=0.0)
    mol.add_bond(first, second, bond_type=1, bond_number=1)
    before = _snapshot(mol)
    with pytest.raises(ValueError, match=r"coordinate|position|z"):
        atv.semiempirical.AM1BCCCharges(correction="bcc").assign(mol)
    assert _snapshot(mol) == before


@pytest.mark.parametrize("coordinate", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_coordinates_are_refused(coordinate):
    mol = mp.Atomistic()
    first = mol.add_atom(atomic_number=1, x=0.0, y=0.0, z=0.0)
    second = mol.add_atom(atomic_number=1, x=coordinate, y=0.0, z=0.0)
    mol.add_bond(first, second, bond_type=1, bond_number=1)
    with pytest.raises(ValueError, match=r"finite|coordinate|position"):
        atv.semiempirical.AM1BCCCharges(correction="bcc").assign(mol)


def test_multiatom_graph_without_connectivity_is_refused_without_mutation():
    mol = mp.Atomistic()
    mol.add_atom(atomic_number=1, x=0.0, y=0.0, z=0.0)
    mol.add_atom(atomic_number=1, x=0.74, y=0.0, z=0.0)
    before = _snapshot(mol)
    with pytest.raises(ValueError, match=r"bond|connect"):
        atv.semiempirical.AM1BCCCharges(correction="bcc").assign(mol)
    assert _snapshot(mol) == before


def test_charge_model_converts_declared_geometry_and_charge_units():
    molecule = _tetrahedron(6)
    native = atv.semiempirical.AM1BCCCharges().assign(molecule)
    for atom in molecule.atoms:
        for axis in ("x", "y", "z"):
            atom[axis] *= 1.0e-10
    si = atv.semiempirical.AM1BCCCharges().assign(molecule, units="si")
    np.testing.assert_allclose(si / 1.602176634e-19, native, rtol=1.0e-10, atol=1.0e-12)


@pytest.mark.parametrize("correction", ["bcc", "abcg2"])
def test_borrowed_am1_result_tracks_successful_assignments(correction):
    model = atv.semiempirical.AM1BCCCharges(atv.semiempirical.AM1(device="cpu"), correction)
    model.assign(_tetrahedron(6))
    result = model.last_am1_result()
    before = np.array(result.mulliken_charges)
    molecule = _tetrahedron(6)
    molecule.atoms[0]["x"] += 0.1
    model.assign(molecule)
    assert result is model.last_am1_result()
    assert result.converged
    assert not np.allclose(result.mulliken_charges, before)
    saved = np.array(result.mulliken_charges)
    with pytest.raises(RuntimeError, match="electron count"):
        model.assign(_tetrahedron(7))
    del model
    gc.collect()
    np.testing.assert_array_equal(result.mulliken_charges, saved)


@pytest.mark.parametrize("correction", ["bcc", "abcg2"])
@pytest.mark.parametrize(
    "species, charge, message",
    [
        (99, 0, "parameters unavailable"),
        (2, 0, "missing BCC correction"),
        (6, 1, "electron count"),
        (6, 8, "electron count"),
    ],
)
def test_invalid_electronic_input_preserves_graph(correction, species, charge, message):
    molecule = _tetrahedron(species)
    before = _snapshot(molecule)
    model = atv.semiempirical.AM1BCCCharges(atv.semiempirical.AM1(charge=charge), correction)
    with pytest.raises(RuntimeError, match=message):
        model.assign(molecule)
    assert _snapshot(molecule) == before


needs_cuda_bcc = pytest.mark.skipif(
    not hasattr(_cpp, "_CudaAM1BCCCharges"), reason="requires the CUDA semiempirical binding"
)


def _assert_refused_in_fp32(model, mol) -> None:
    """The device NDDO has no FP32 path: it refuses before touching the graph."""
    before = _snapshot(mol)
    with pytest.raises(ValueError, match="CUDA NDDO requires FP64 Frame storage"):
        model.assign(mol)
    assert _snapshot(mol) == before


@needs_cuda_bcc
@pytest.mark.parametrize("correction", ["bcc", "abcg2"])
@pytest.mark.parametrize("species, charge", [(6, 0), (7, 1)])
def test_cuda_assignment_matches_cpu_without_graph_mutation(species, charge, correction):
    mol = _tetrahedron(species, charge)
    before = _snapshot(mol)
    method = atv.semiempirical.AM1(charge=charge)
    method.set_convergence(1e-10)
    cpu = atv.semiempirical.AM1BCCCharges(method, correction)
    gpu = atv.semiempirical.AM1BCCCharges(method, correction, device="cuda")
    if narrowed("cuda"):
        _assert_refused_in_fp32(gpu, mol)
        return
    np.testing.assert_allclose(gpu.assign(mol), cpu.assign(mol), atol=0, rtol=1e-9)
    raw = gpu.last_am1_result()
    assert raw.converged and "CUDA" in raw.reference
    np.testing.assert_allclose(raw.mulliken_charges, cpu.last_am1_result().mulliken_charges, atol=0, rtol=1e-9)
    assert _snapshot(mol) == before


@needs_cuda_bcc
@pytest.mark.parametrize("correction", ["bcc", "abcg2"])
@pytest.mark.parametrize("name", ["acetate", "pyridine"])
def test_cuda_assignment_resolves_small_catalogue_charges(name, correction):
    import molpy.io

    frame = molpy.io.read_mol2(Path(__file__).resolve().parents[2] / f"tests/data/{name}.mol2")
    mp.Element.fill_atomic_numbers(frame)
    mol = mp.Atomistic.from_frame(frame)
    method = atv.semiempirical.AM1(charge={"acetate": -1, "pyridine": 0}[name])
    method.set_convergence(1e-10)
    cpu = atv.semiempirical.AM1BCCCharges(method, correction, device="cpu")
    gpu = atv.semiempirical.AM1BCCCharges(method, correction, device="cuda")
    if narrowed("cuda"):
        _assert_refused_in_fp32(gpu, mol)
        return
    np.testing.assert_allclose(gpu.assign(mol), cpu.assign(mol), atol=0, rtol=1e-9)


@needs_cuda_bcc
def test_cuda_budget_exhaustion_does_not_publish_charges():
    mol = _tetrahedron(6)
    before = _snapshot(mol)
    method = atv.semiempirical.AM1(device="cuda")
    method.set_max_iter(1)
    model = atv.semiempirical.AM1BCCCharges(method)
    if narrowed("cuda"):
        _assert_refused_in_fp32(model, mol)
        return
    with pytest.raises(RuntimeError, match="did not converge"):
        model.assign(mol)
    assert not model.last_am1_result().converged
    assert _snapshot(mol) == before
