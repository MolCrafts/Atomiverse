"""Evaluate owns the classical components converted from parameter mirrors."""

import os

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

from atomiverse import Evaluate
from atomiverse._binding import _cpp
from atomiverse.neighbor import NeighborList
from atomiverse.potentials import angle, bond, dihedral, pair

needs_neighbor = pytest.mark.skipif(
    not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR"
)


def _frame(topology=None, *, typed=True, charges=None):
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    f.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    for key, col in zip("xyz", ([4, 5, 5.5, 6], [4, 4.5, 5, 5.2], [4, 4.25, 5, 6])):
        atoms.insert(key, np.array(col, dtype=np.float64))
    if typed:
        atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
    if charges is not None:
        atoms.insert("charge", np.array(charges, dtype=np.float64))
    f["atoms"] = atoms
    if topology:
        block = molpy.Block()
        for i, key in enumerate(
            {"bonds": "ij", "angles": "ijk", "dihedrals": "ijkl"}[topology]
        ):
            block.insert("atom" + key, np.array([i], dtype=np.uint64))
        block.insert("type_id", np.array([1], dtype=np.uint64))
        f[topology] = block
    return f


@pytest.mark.parametrize(
    ("capsule", "diagnostic"),
    [
        (None, "object has no _ffi_frameref_capsule"),
        (object, "did not return a PyCapsule"),
        (lambda: np.zeros(1).__dlpack__(), 'capsule is named "dltensor"'),
    ],
)
def test_run_rejects_invalid_frame_capsule_and_recovers(capsule, diagnostic):
    class InvalidFrame:
        if capsule is not None:
            _ffi_frameref_capsule = staticmethod(capsule)

    ev = Evaluate(units="lj").set_evaluator(bond.Harmonic([0, 3], [1, 1.2]))
    with pytest.raises(RuntimeError, match=diagnostic):
        ev.run(InvalidFrame())
    frame = _frame("bonds")
    ev.run(frame)
    assert frame.meta["energy"] == pytest.approx(3 * (np.sqrt(1.3125) - 1.2) ** 2)


def test_run_rechecks_bond_tags_after_reordering_and_rejects_duplicates():
    ev = Evaluate(units="lj").set_evaluator(bond.Harmonic([0, 3], [1, 1.2]))
    for tags in ([81, 4, 32, 17], [81, 4, 32, 17], [81, 32, 4, 17]):
        frame = _frame("bonds")
        frame["atoms"].insert("tag", np.array(tags, dtype=np.int32))
        ev.run(frame)
        assert frame.meta["energy"] == pytest.approx(3 * (np.sqrt(1.3125) - 1.2) ** 2)
    # Mutate the same input after a successful pass. A failed import must
    # also discard the old order before the next call.
    frame["atoms"].insert("tag", np.array([81, 32, 4, 4], dtype=np.int32))
    with pytest.raises(RuntimeError, match="duplicate atom tag"):
        ev.run(frame)
    frame["atoms"].insert("tag", np.array([81, 32, 4, 17], dtype=np.int32))
    ev.run(frame)
    assert frame.meta["energy"] == pytest.approx(3 * (np.sqrt(1.3125) - 1.2) ** 2)


def test_run_rechecks_bond_endpoints_after_topology_edits():
    frame = _frame("bonds")
    driver = Evaluate(units="lj").set_evaluator(bond.Harmonic([0, 3], [1, 1.2]))
    driver.run(frame)
    frame["bonds"].insert("atomj", np.array([2], dtype=np.uint64))
    driver.run(frame)
    assert frame["atoms"]["fx"][1] == 0
    assert frame["atoms"]["fx"][2] != 0
    frame["bonds"].insert("atomi", np.array([4], dtype=np.uint64))
    with pytest.raises(RuntimeError, match="outside the atoms block"):
        driver.run(frame)


def test_run_preserves_signed_image_columns():
    frame = _frame("bonds")
    images = np.arange(-6, 6, dtype=np.int32).reshape(3, 4)
    for key, values in zip(("ix", "iy", "iz"), images, strict=True):
        frame["atoms"].insert(key, values.copy())
    Evaluate(units="lj").set_evaluator(bond.Harmonic([0, 3], [1, 1.2])).run(frame)
    for key, values in zip(("ix", "iy", "iz"), images, strict=True):
        np.testing.assert_array_equal(frame["atoms"][key], values)


def test_run_replaces_forces_and_preserves_bond_inputs_on_reuse():
    frame = _frame("bonds", charges=[1, -1, 2, -2])
    atoms = frame["atoms"]
    atoms.insert("vx", np.array([-0.0, 1.0, 2.0, 3.0]))
    before = {key: atoms[key].copy() for key in ("charge", "vx", "x")}
    driver = Evaluate(units="lj").set_evaluator(bond.Harmonic([0, 3], [1, 1.2]))
    driver.run(frame)
    expected = frame["atoms"]["fx"].copy()
    frame["atoms"].insert("fx", np.full(4, 99.0))
    driver.run(frame)
    np.testing.assert_array_equal(frame["atoms"]["fx"], expected)
    for key, values in before.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)


def test_harmonic_preserves_zero_normal_force_in_tilted_cell():
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.from_lengths_tilts([16, 20, 24], [2, 1, 3])
    atoms = molpy.Block()
    for key, values in zip("xyz", ([8, 9], [8, 9], [8, 8]), strict=True):
        atoms.insert(key, np.array(values, dtype=float))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in zip(("atomi", "atomj", "type_id"), (0, 1, 0), strict=True):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    Evaluate(units="metal").set_evaluator(bond.Harmonic([2.0], [2.5])).run(frame)
    f = 4 * (2.5 / np.sqrt(2) - 1)
    np.testing.assert_array_equal(frame["atoms"]["fz"], [0, 0])
    for key in ("fx", "fy"):
        np.testing.assert_allclose(frame["atoms"][key], [-f, f], rtol=1e-9, atol=0)
    np.testing.assert_allclose(
        frame.meta["energy"], 2 * (np.sqrt(2) - 2.5) ** 2, rtol=1e-9, atol=0
    )
    np.testing.assert_allclose(
        frame.meta["stress"], [f, f, 0, f, 0, 0], rtol=1e-8, atol=0
    )


@pytest.mark.parametrize(
    "topology,term",
    [
        ("bonds", bond.Harmonic([0, 3], [1, 1.2])),
        ("angles", angle.Harmonic([0, 2], [1, 1.5])),
        ("angles", angle.Cosine([0, 2])),
        ("dihedrals", dihedral.MultiHarmonic([[0] * 5, [1, -2, 3, 0.2, -0.1]])),
        pytest.param(
            None,
            pair.Born([0], [0], [10], [0.3], [0.5], [0.2], [0.1], 3),
            marks=needs_neighbor,
        ),
    ],
)
def test_set_evaluator_uses_frame_types(topology, term):
    f = _frame(topology)
    driver = Evaluate(units="lj")
    if topology is None:
        driver.set_neighbor(NeighborList(3, 0.5))
    driver.set_evaluator(term).run(f)
    assert np.isfinite(f.meta["energy"]) and f.meta["energy"] != 0
    stress = np.asarray(f.meta["stress"])
    assert stress.shape == (6,) and np.isfinite(stress).all() and stress.any()
    forces = np.column_stack([f["atoms"][key] for key in ("fx", "fy", "fz")])
    assert np.isfinite(forces).all() and forces.any()
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)


def test_harmonic_bond_rejects_mismatched_tables_at_attachment():
    with pytest.raises(ValueError, match="K and r0 must have the same length"):
        Evaluate(units="lj").set_evaluator(bond.Harmonic([0, 3], [1]))


def test_harmonic_bond_rejects_missing_type_at_run():
    driver = Evaluate(units="lj").set_evaluator(bond.Harmonic([3], [1]))
    with pytest.raises(ValueError, match="bond type"):
        driver.run(_frame("bonds"))


def _bond_geometry(device):
    if device == "cuda" and _cpp._cuda_precision != "double":
        # r = 3/4 and (r - rest) / r = -1/2 are exact even in float32.
        return 1.125, (0.5, 0.5, 0.25)
    return 1.2, (0.75, 0.5, 0.25)


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaEvaluate") else ["cpu"]
)
@pytest.mark.parametrize("positive_rest", [False, True])
@pytest.mark.parametrize("origin,coincident", [(4, True), (4, False), (11.75, False)])
def test_harmonic_bond_force_and_virial(device, positive_rest, origin, coincident):
    rest, offset = _bond_geometry(device)
    if not positive_rest:
        rest = 0
    if coincident:
        offset = (0, 0, 0)
    f = _frame("bonds")
    for key, start, delta in zip("xyz", (origin, 4, 4), offset):
        f["atoms"].insert(key, np.array([float(start), (start + delta) % 12, 5, 6]))
    Evaluate(device=device, units="lj").set_evaluator(
        bond.Harmonic([0, 3], [0, rest])
    ).run(f)

    r = np.linalg.norm(offset)
    energy = 3 * (r - rest) ** 2
    force = 6 * (r - rest) * np.array(offset) / r if r else np.zeros(3)
    _assert_bond_result(f, device, energy, force, offset, 0)


@needs("ATV_BUILD_MD")
@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"]
)
@pytest.mark.parametrize("types", [(1, 2), (2, 1)])
def test_harmonic_bond_coincidence_in_mixed_chain(device, types):
    from atomiverse.md import MD

    f = _frame()
    length, offset = _bond_geometry(device)
    d = np.array(offset)
    for key, delta in zip("xyz", d):
        f["atoms"].insert(key, np.array([4.0, 4.0, 4 + delta, 6.0]))
        f["atoms"].insert("v" + key, np.zeros(4))
    f["atoms"].insert("mass", np.ones(4))
    bonds = molpy.Block()
    for key, values in zip(("atomi", "atomj", "type_id"), ([0, 1], [1, 2], types)):
        bonds.insert(key, np.array(values, dtype=np.uint64))
    f["bonds"] = bonds
    k, rest = [0, 3, 4], [0, 0, length]
    driver = MD(device=device, units="lj", dt=0.001)
    driver.set_evaluator(bond.Harmonic(k, rest))
    if device == "cuda":
        driver.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
    driver.run(f, 0)

    first, second = types
    r = np.linalg.norm(d)
    energy = k[first] * rest[first] ** 2 + k[second] * (r - rest[second]) ** 2
    force = 2 * k[second] * (r - rest[second]) * d / r
    _assert_bond_result(f, device, energy, force, d, 1)


def _assert_bond_result(f, device, energy, force, offset, start):
    rtol = 1e-12 if device == "cpu" else 1e-9
    virial = -np.outer(offset, force)
    if device == "cuda" and _cpp._cuda_precision != "double":
        # force_codec.h stores 2**32 ticks per kJ/mol/nm. Force columns
        # scale in float32 before truncation, while virials use raw forces.
        scale = 2**32 * 964.8533212331002
        ticks = np.trunc(force.astype(np.float32) * np.float32(scale))
        force = ticks.astype(np.float64) / scale
    expected = np.zeros((4, 3))
    expected[start : start + 2] = force, -force
    for key in ("energy", "energy_bond"):
        assert f.meta[key] == pytest.approx(energy, rel=rtol, abs=0)
    forces = np.column_stack([f["atoms"][key] for key in ("fx", "fy", "fz")])
    np.testing.assert_allclose(forces, expected, rtol=rtol, atol=0)
    np.testing.assert_allclose(
        f.meta["stress"],
        virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
        rtol=rtol,
        atol=0,
    )


def test_set_evaluator_rejects_mismatched_born_columns():
    with pytest.raises(ValueError, match="same length"):
        Evaluate().set_evaluator(pair.Born([0], [0], [], [1], [1], [1], [1], 3))


@needs_neighbor
def test_run_requires_born_types():
    driver = Evaluate(units="lj").set_neighbor(NeighborList(3, 0.5))
    driver.set_evaluator(pair.Born([0], [0], [10], [0.3], [0.5], [0.2], [0.1], 3))
    with pytest.raises(RuntimeError, match="type"):
        driver.run(_frame(typed=False))


@needs("ATV_BUILD_MD")
def test_run_field_requires_explicit_charges_after_another_registration():
    from atomiverse.md import FixEfield

    driver = Evaluate(units="lj").set_evaluator(FixEfield(0.1, -0.2, 0.35))
    driver.set_evaluator(angle.Cosine([1, 2]))
    with pytest.raises(RuntimeError, match="FixEfield requires a charge"):
        driver.run(_frame("angles"))
    f = _frame("angles", charges=[0] * 4)
    driver.run(f)
    assert np.isfinite(f.meta["energy"])


def test_failed_registration_does_not_require_charge():
    driver = Evaluate(units="lj")
    with pytest.raises(ValueError, match="alpha"):
        driver.set_evaluator(pair.LJCutCoulLong([pair.LJTypeCoeff(0, 0, 0.1, 1)], 0, 3))
    f = _frame("angles")
    driver.set_evaluator(angle.Cosine([1, 2])).run(f)
    assert np.isfinite(f.meta["energy"])


@pytest.fixture
def real():
    return pair.LJCutCoulLong([pair.LJTypeCoeff(0, 0, 0.1, 1)], 0.35, 3)


@needs_neighbor
def test_build_requires_reciprocal_partner(real):
    driver = Evaluate().set_neighbor(NeighborList(3, 0.5)).set_evaluator(real)
    with pytest.raises(RuntimeError, match="reciprocal-space partner"):
        driver.build()


@needs_neighbor
@needs("ATV_BUILD_KSPACE")
@pytest.mark.parametrize("mode", ["pme", "spacing", "mesh"])
def test_set_evaluator_snapshots_special_weights(mode, real):
    from atomiverse.longrange import KSpacePME, KSpacePPPM

    mesh = {
        "pme": KSpacePME(0.35, 0.5, 6),
        "spacing": KSpacePPPM(0.35, 0.5, 6),
        "mesh": KSpacePPPM(0.35, mesh=(24, 24, 24)),
    }[mode]
    first = Evaluate(units="lj").set_neighbor(NeighborList(3, 0.5))
    # Bond terms alone need no special shells. A mixed plan still
    # needs them regardless of which evaluator was mounted first.
    first.set_evaluator(bond.Harmonic([0, 3], [1, 1.2]))
    first.set_evaluator(real).set_evaluator(mesh)
    real.set_special_bonds(0.25, 0.5, 0.75, 0.875, 0.625, 0.375)
    second = Evaluate(units="lj").set_neighbor(NeighborList(3, 0.5))
    second.set_evaluator(mesh).set_evaluator(real)
    second.set_evaluator(bond.Harmonic([0, 3], [1, 1.2]))
    a, b = [_frame("bonds", charges=[1, -1, 0.5, -0.5]) for _ in range(2)]
    for driver, f in ((first, a), (second, b)):
        with pytest.raises(RuntimeError, match="requires a charge"):
            driver.run(_frame("bonds"))
        driver.run(f)
    assert a.meta["energy"] != pytest.approx(b.meta["energy"])
    assert not np.allclose(a["atoms"]["fx"], b["atoms"]["fx"])


@needs_neighbor
@needs("ATV_BUILD_KSPACE")
def test_build_rejects_invalid_splits(real):
    from atomiverse.longrange import KSpacePME, KSpacePPPM

    mesh = KSpacePME(0.35)
    for terms, error in (
        ([mesh], "real-space partner"),
        ([real, mesh, mesh], "duplicate reciprocal"),
        ([real, real, mesh], "duplicate real"),
        ([real, KSpacePME(0.4)], "alpha mismatch"),
        ([real, KSpacePPPM(0.4)], "alpha mismatch"),
    ):
        driver = Evaluate().set_neighbor(NeighborList(3, 0.5))
        for term in terms:
            driver.set_evaluator(term)
        with pytest.raises(RuntimeError, match=error):
            driver.build()


@needs("ATV_BUILD_KSPACE")
def test_pppm_rejects_invalid_mesh():
    from atomiverse.longrange import KSpacePPPM

    with pytest.raises(ValueError, match="mesh"):
        KSpacePPPM(0.35, mesh=(16, 0, 16))


@needs_neighbor
@pytest.mark.parametrize("explicit", [True, False])
def test_run_preserves_atom_and_topology_identity_after_sort(explicit):
    from atomiverse.potentials import GbObc2

    f = _frame(charges=[0.1, -0.3, 0.4, -0.2])
    f.meta["units_style"] = "real"
    atoms = f["atoms"]
    tags = np.array([81, 4, 32, 17] if explicit else range(4), dtype=np.int32)
    if explicit:
        atoms.insert("tag", tags.copy())
    columns = {
        "x": np.array([10.0, 2.0, 8.0, 3.0]),
        "vx": np.array([1.0, 2.0, 3.0, 4.0]),
        "type_id": np.array([1, 0, 0, 1], dtype=np.uint64),
        "atomic_number": np.array([6, 8, 1, 7], dtype=np.uint64),
        "mass": np.array([12.0, 16.0, 1.0, 14.0]),
        "ix": np.array([1, -2, 3, 0], dtype=np.int32),
    }
    for key, values in columns.items():
        atoms.insert(key, values.copy())
    endpoints = {"bonds": "ij", "angles": "ijk", "dihedrals": "ijkl", "impropers": "ijkl"}
    rows = [2, 0, 3, 1]
    for name, keys in endpoints.items():
        block = molpy.Block()
        for i, key in enumerate(keys):
            block.insert("atom" + key, np.array([rows[i]], dtype=np.uint64))
        block.insert("type_id", np.array([1], dtype=np.uint64))
        f[name] = block

    for fresh in (True, False, True):
        if fresh:
            gb = GbObc2([1.5, 1.7], [0.8, 0.9], GbObc2.Mode.CutoffPeriodic, 5)
            driver = Evaluate(units="real").set_neighbor(NeighborList(5, 0.5))
            driver.set_evaluator(gb)
        charges = -np.array(f["atoms"]["charge"])
        f["atoms"].insert("charge", charges.copy())
        driver.run(f)
        if fresh:
            assert not np.array_equal(gb.radius_tags, tags)
        assert ("tag" in f["atoms"]) == explicit
        returned = np.asarray(f["atoms"]["tag"]) if explicit else tags
        np.testing.assert_array_equal(returned, tags)
        for key, values in {**columns, "charge": charges}.items():
            np.testing.assert_array_equal(f["atoms"][key], values)
        for name, keys in endpoints.items():
            resolved = [returned[f[name]["atom" + key][0]] for key in keys]
            np.testing.assert_array_equal(resolved, tags[rows[:len(keys)]])


def test_multi_harmonic_requires_a_row_for_the_raw_type():
    f = _frame("dihedrals")
    with pytest.raises(ValueError, match="raw type_id 1 outside Cn table of size 1"):
        Evaluate(device="cpu", units="lj").set_evaluator(
            dihedral.MultiHarmonic([[2.0]])
        ).run(f)
    Evaluate(device="cpu", units="lj").set_evaluator(
        dihedral.MultiHarmonic([[0.0], [2.0]])
    ).run(f)
    assert f.meta["energy"] == 2.0
