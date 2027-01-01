"""Paths and enhanced sampling: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
import molpy
import numpy as np
from model import _FF, _PAIRS, FORCE, SIZE, STRESS, SYMMETRY, Method, _exchange_slot, _hremd_system, _start, classical
from systems import (
    System,
    argon,
    chain,
    three_atoms,
)


def _periodic_hill(frame, want):
    """Keep the deposition geometry fixed across all finite differences."""
    target = [frame["atoms"][axis][:4].copy() for axis in "xyz"]
    for axis, column in zip("xyz", ([5, 5, 6, 6], [6, 5, 5, 4], [5, 5, 5, 4.75]), strict=True):
        frame["atoms"][axis][:4] = column
    md = atv.md.MD(dt=0.0, units="metal")
    md.set_evaluator(atv.bias.Metadynamics1D(atv.bias.DihedralCV(1, 2, 3, 4), 0.1, 0.75, 300, pace=1, periodic=True))
    md.run(frame, 2)
    for axis, column in zip("xyz", target, strict=True):
        frame["atoms"][axis][:4] = column
    md.run(frame, 0)


def _neb_dimer():
    return System(
        np.ones(2, dtype=int),
        np.array([[9.5, 10.0, 10.0], [10.5, 10.0, 10.0]]),
        np.eye(3) * 20,
        "metal",
        topology={"bonds": np.array([[0, 1]])},
    )


def _neb_evaluators(frame, _want):
    # Every translated copy follows the same local path. The spring lengths
    # scale as sqrt(N) and each copy's tangent block as 1/sqrt(N).
    centers = frame["atoms"]["x"] + 1.0
    y0 = frame["atoms"]["y"] - 0.25

    def well(f):
        atoms = f["atoms"]
        x = atoms["x"] - centers
        f.meta["energy"] = float(np.sum((x**2 - 1) ** 2))
        atoms["fx"] = 4 * x * (1 - x**2)
        atoms["fy"] = atoms["fz"] = np.zeros_like(x)

    def confinement(f):
        atoms = f["atoms"]
        y = atoms["y"] - y0
        f.meta["energy"] = float(np.sum(y**2))
        atoms["fy"] = -2 * y
        atoms["fx"] = atoms["fz"] = np.zeros_like(y)

    tail = []
    for x in (-0.5, 0.125, 0.75, 1.0):
        image = frame.copy()
        image["atoms"]["x"] = centers + x
        tail.append(image)
    band = atv.path.NEB(tail[-1], tail[:-1], 2.0, climb_after=0)
    band.set_evaluator(well)
    band.set_evaluator(confinement)
    band.run(frame, 1)
    peak = band.images[band.climbing_image]
    frame.meta["energy"] = peak.meta["energy"]
    for key in ("fx", "fy", "fz"):
        frame["atoms"][key] = peak["atoms"][key].copy()


def _neb_initial_band(frame, want):
    # Each copy follows the same path about its own center. Doubling the
    # system scales distances by sqrt(2) and each tangent block by 1/sqrt(2).
    xyz = np.column_stack([frame["atoms"][k] for k in "xyz"])
    centers = xyz.reshape(-1, 2, 3).mean(axis=1)
    tail = []
    for dx, dy in [(1.0, 0.75), (1.875, 1.0), (2.0, 1.5), (2.875, 0.0)]:
        image = frame.copy()
        offset = np.outer([-0.5, 0.5], [dx, dy, 0.0])
        positions = (centers[:, None, :] + offset).reshape(-1, 3)
        for key, column in zip("xyz", positions.T, strict=True):
            image["atoms"].insert(key, column.copy())
        tail.append(image)
    band = atv.path.NEB(tail[-1], tail[:-1], 2.0, climbing=False)
    bond = atv.potentials.bond
    band.set_evaluator(bond.Class2([bond.Class2Coeff(1, 2.0, -2.0, 0.0, 1.0)]))
    band.run(frame, 1)
    peak = band.images[2]
    frame.meta["energy"] = peak.meta["energy"]
    for key in ("fx", "fy", "fz"):
        frame["atoms"].insert(key, peak["atoms"][key].copy())


def _metad_history(frame, want):
    """Hold the history fixed while probing the slope away from the hill center."""
    system = argon()
    displacement = np.zeros_like(system.xyz)
    displacement[1] = 0.05 * (system.xyz[1] - system.xyz[0])
    cv = atv.bias.DistanceCV(1, 2)
    seed = atv.bias.Metadynamics1D(cv, 0.1, 0.2, 300, pace=3)
    _start(system.moved(displacement).frame(), seed, steps=4)
    restored = atv.bias.Metadynamics1D(cv, 0.1, 0.2, 300, pace=3)
    restored.set_history(seed.history())
    _start(frame, restored)


def _metad_multi(frame, want):
    """Probe the same joint distance-angle hill under each displacement and strain."""
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    bias = atv.bias.Metadynamics([atv.bias.DistanceCV(1, 2), atv.bias.AngleCV(1, 2, 3)], 0.1, [0.5, 0.5], 1, pace=1)
    driver.set_evaluator(bias)
    xyz = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    reference = three_atoms().xyz
    reference[0] = reference[1] - [1.5, 0.8, 0]
    for axis, column in zip("xyz", reference.T, strict=True):
        frame["atoms"].insert(axis, column.copy())
    driver.run(frame, 2)
    for axis, column in zip("xyz", xyz.T, strict=True):
        frame["atoms"].insert(axis, column.copy())
    driver.run(frame, 0)
    assert bias.n_hills() == 1


def _opes_1d(frame, want):
    """Freeze the same two unequal kernels for every displacement and strain."""
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    bias = atv.bias.OPES1D(atv.bias.DistanceCV(1, 2), 0.5, 1, 4, bias_factor=5, pace=1)
    driver.set_evaluator(bias)
    xyz = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    reference = three_atoms().xyz
    for radius, steps in ((2, 2), (2.5, 1)):
        reference[0] = reference[1] - [radius, 0, 0]
        for axis, column in zip("xyz", reference.T, strict=True):
            frame["atoms"].insert(axis, column.copy())
        driver.run(frame, steps)
    for axis, column in zip("xyz", xyz.T, strict=True):
        frame["atoms"].insert(axis, column.copy())
    driver.run(frame, 0)
    assert bias.centers() == [2, 2.5]


def _rmsd_metadynamics(frame, want):
    """Hold the same reference and one hill fixed under every displacement and strain."""
    system = argon(3)
    center = system.cell.sum(axis=1) / 2
    reference = system.moved(0.05 * (center - system.xyz)).frame()
    xyz = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    for axis in "xyz":
        frame["atoms"][axis][:] = reference["atoms"][axis]
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    driver.set_evaluator(atv.bias.Metadynamics1D(atv.bias.RmsdCV(reference), 0.1, 0.25, 300, pace=1))
    driver.run(frame, 2)
    for axis, column in zip("xyz", xyz.T, strict=True):
        frame["atoms"][axis][:] = column
    driver.run(frame, 0)


def anchored_well():
    return System(
        np.ones(4, dtype=int),
        np.array([[7.25, 8, 8], [4, 8, 8], [6, 8, 8], [10, 8, 8]]),
        units="metal",
        columns={"fixed": np.array([0, 1, 1, 1], dtype=np.int32)},
        topology={"bonds": [[0, 1], [0, 2], [0, 3], [2, 3]]},
    )


def anchored_lj():
    x = 0.25 - np.sqrt(2 ** (1 / 3) - 1)
    return System(
        np.full(3, 18),
        np.array([[0.25, 3, 4], [0.25, 5, 4], [x, 4, 4]]),
        np.eye(3) * 8,
        "metal",
        columns={"fixed": np.array([1, 1, 0], dtype=np.int32)},
    )


def neb_lj(frame, _want):
    end = frame.copy()
    mobile = np.asarray(frame["atoms"]["fixed"]) == 0
    end["atoms"]["x"] = np.asarray(frame["atoms"]["x"]) + 2 * np.sqrt(2 ** (1 / 3) - 1) * mobile
    band = atv.path.NEB(end, 5, 2.0, climb_after=0, ftol=1e-10)
    band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    band.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    band.run(frame, 5)
    assert band.converged and band.climbing_image == 2
    peak = band.images[band.climbing_image]
    frame.meta["energy"] = peak.meta["energy"]
    for key in ("fx", "fy", "fz"):
        frame["atoms"][key] = np.asarray(peak["atoms"][key])


def _dimer_step(frame, _want):
    # One and two isolated bonds both take an uncapped half-force step.
    search = atv.path.Dimer(dR=0.5, rot_tol=1e-12)
    search.set_evaluator(atv.potentials.bond.Harmonic([0.0, 0.125], [0.0, 0.0]))
    assert search.run(frame, 1) == 1
    assert not search.converged


def fixed_dimer(frame, want):
    """Stationarity cancels the free-coordinate term in the relaxed energy derivative."""
    atoms = frame["atoms"]
    axes = molpy.Block()
    axes.insert("tag", np.asarray(atoms["tag"][:1], dtype=np.int32))
    for key in "xyz":
        axes.insert("fixed_" + key, np.array([int(key == "z")], dtype=np.int32))
    frame["fixed_axes"] = axes
    initial = np.column_stack([atoms[k] for k in "xyz"])

    def quadratic(image):
        sites = image["atoms"]
        r = np.column_stack([sites[k] for k in "xyz"])
        np.testing.assert_array_equal(r[1:], initial[1:])
        assert r[0, 2] == initial[0, 2]
        x, y, z = r[0] - r[1] - (4, -0.25, 0)
        image.meta["energy"] = float(-x * x + y * y - 3 * z * z + 3 * z)
        for key, value in zip("xyz", (2 * x, -2 * y, 6 * z - 3), strict=True):
            sites["f" + key] = np.array([value, -value, 0.0, 0.0])

    search = atv.path.Dimer(seed=42, rot_tol=1e-10, f_tol=1e-10)
    search.set_evaluator(quadratic)
    search.run(frame, 20)
    assert search.converged


def fixed_band(method):
    def solve(frame, want):
        atoms = frame["atoms"]
        fixed = np.asarray(atoms["fixed"])
        locked = fixed == 1
        # The last bond joins two anchors, so the peak has a nonzero extensive energy.
        frame["bonds"]["type_id"] = np.tile(np.array([1, 2, 2, 2], dtype=np.uint64), len(fixed) // 4)
        end = frame.copy()
        end["atoms"]["x"] = np.asarray(atoms["x"]) + 1.5 * ~locked
        bond = atv.potentials.bond
        term = bond.Class2([bond.Class2Coeff(1, 4, -2, 0, 1), bond.Class2Coeff(2, 2, 0.25, 0, 0)])
        if method in ("string", "growing-string"):
            if method == "growing-string":
                spacing = 1.5 * np.sqrt(np.count_nonzero(~locked)) / 8
                band = atv.path.GrowingString(spacing, f_tol=1e-10)
            else:
                band = atv.path.StringMethod(9, f_tol=1e-10)
            band.set_evaluator(term)
            band.run(frame, end)
            assert band.n_images == 9
            images = [band.image(i) for i in range(band.n_images)]
        else:
            band = atv.path.NEB(end, 9, 2.0, ftol=1e-10)
            band.set_evaluator(term)
            band.run(frame, 100)
            images = band.images
        assert band.converged
        for image in images:
            np.testing.assert_array_equal(image["atoms"]["fixed"], fixed)
            for k in "xyz":
                assert np.asarray(image["atoms"][k])[locked].tobytes() == np.asarray(atoms[k])[locked].tobytes()
        peak = max(images, key=lambda image: image.meta["energy"])
        frame.meta["energy"] = peak.meta["energy"]
        for k in ("fx", "fy", "fz"):
            atoms[k] = np.asarray(peak["atoms"][k])

    return solve


def _hremd_soft(frame, _want):
    """Follow the displaced walker from the right slot into the left on a guaranteed swap."""
    h = atv.path.HRemd([0.6, 1.0], 120.0, 0.001, 5, 11, 0.1, units="metal")
    h.set_evaluator(atv.potentials.pair.LJSoft(0.0104, 3.4, 8.5, p=2))
    h.set_evaluator(atv.potentials.bond.Harmonic([0, 0.2], [0, 3.64]))
    h.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
    incoming = frame.copy()
    other = _hremd_system().moved(np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]])).frame()
    assert h.attempt(other, incoming, 0, 0.0).accepted
    frame["atoms"] = other["atoms"]
    frame.meta["energy"] = other.meta["energy"]


# fmt: off
METHODS = [
    Method("coordination-cv", lambda: System(
        np.full(4, 18), np.array([[1.25, 5., 5.], [27.5, 6.25, 6.875], [3.75, 8.125, 6.25], [26.25, 7.5, 3.75]]),
        cell=30 * np.eye(3), units="metal", columns={"group_mask": np.array([1, 3, 3, 2], dtype=np.uint64)},
    ), classical(7.5, lambda: atv.bias.HarmonicBias(atv.bias.CoordinationCV(2.5, 7.5), 2.5, 1.25)),
        frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PATH", "ATV_BUILD_EVALUATE", *_PAIRS)),
    Method("dimer", lambda: System(
        np.array([1, 1]), np.array([[0., 0., 0.], [1., 0., 0.]]),
        units="metal", topology={"bonds": np.array([[0, 1]])},
    ), _dimer_step, frozenset({SYMMETRY, SIZE}), ("ATV_BUILD_PATH", _FF)),
    Method("dimer-fixed-axes", anchored_well, fixed_dimer, frozenset({FORCE}), ("ATV_BUILD_PATH",)),
    Method("fixed-string", anchored_well, fixed_band("string"), frozenset({SIZE}), ("ATV_BUILD_PATH", "ATV_BUILD_CLASS2")),
    Method("growing-string", anchored_well, fixed_band("growing-string"), frozenset({SIZE}), ("ATV_BUILD_PATH", "ATV_BUILD_CLASS2")),
    Method("fixed-neb", anchored_well, fixed_band("neb"), frozenset({SIZE}), ("ATV_BUILD_PATH", "ATV_BUILD_CLASS2")),
    Method("neb-lj", anchored_lj, neb_lj, frozenset({SIZE}), ("ATV_BUILD_PATH", *_PAIRS)),
    Method("periodic-dihedral-hills", chain, _periodic_hill, frozenset({FORCE}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("periodic-dihedral-umbrella", chain, classical(None, lambda: atv.bias.HarmonicBias(
        atv.bias.DihedralCV(1, 2, 3, 4), 2, -3, periodic=True)), frozenset({FORCE}), ("ATV_BUILD_PATH",)),
    Method("hremd-slot", _hremd_system, lambda f, w: _exchange_slot(f, w, hamiltonian=True), frozenset({FORCE}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("hremd-soft", _hremd_system, _hremd_soft, frozenset({FORCE}), ("ATV_BUILD_PATH", "ATV_BUILD_MD", *_PAIRS, "ATV_BUILD_EVALUATE")),
    Method("rest2-typed", lambda: System(
        np.array([6, 8, 1, 6, 8, 1]),
        np.array([[1.2, 1.5, 1.7], [3.7, 1.8, 2.1], [2.1, 4.8, 2.5],
                  [4.8, 5.2, 3.2], [6.8, 2.3, 4.6], [7.6, 5.1, 5.3]]),
        np.eye(3) * 24, "metal", np.array([0, 1, 2, 0, 1, 2]),
        {"charge": np.array([0.12, -0.18, 0.06, -0.10, 0.16, -0.06]), "solute": np.array([1, 1, 1, 0, 0, 0], np.uint64)},
        {"bonds": np.array([[0, 1], [1, 2], [2, 3], [4, 5]])},
    ), lambda frame, want: atv.path.Rest2(
        300, [atv.potentials.pair.LJTypeCoeff(i, j, 0.005 + 0.001 * i, 2.1 + 0.2 * j)
              for i in range(3) for j in range(i, 3)], 9, 14.3996454784255, {1: (0.45, 2.4)},
    ).evaluate(frame, 0.25), frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PATH", "ATV_BUILD_MD", *_PAIRS), strain="axes"),
    Method("metad-history", argon, _metad_history, frozenset({FORCE}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("flat-bottom-bias", lambda: argon(3), classical(None, lambda: atv.bias.HarmonicBias(atv.bias.DistanceCV(1, 2), 2.0, lower=1.0, upper=2.0)), frozenset({FORCE, STRESS}), ("ATV_BUILD_PATH",)),
    Method("metad-multi", three_atoms, _metad_multi, frozenset({FORCE, STRESS}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("opes-1d", three_atoms, _opes_1d, frozenset({FORCE, STRESS}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("rmsd-metadynamics", lambda: argon(3), _rmsd_metadynamics, frozenset({FORCE, STRESS}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("neb-evaluators", lambda: System(np.array([1]), np.array([[9., 10., 10.]]), np.eye(3) * 20, "metal"), _neb_evaluators, frozenset({SIZE}), ("ATV_BUILD_PATH",)),
    Method("neb-initial-band", _neb_dimer, _neb_initial_band, frozenset({SIZE}), ("ATV_BUILD_PATH", "ATV_BUILD_CLASS2")),
]
# fmt: on
