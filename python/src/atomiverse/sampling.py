"""Equilibrium endpoint and window measurements for external free-energy analysis."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import isfinite

from molpy import Frame

from ._binding import _cpp
from .driver import Evaluate
from .units import _reference, from_style


@dataclass(frozen=True, slots=True)
class WorkRecord:
    """One signed reduced work measurement with energies in run units."""

    endpoint_a: str
    endpoint_b: str
    source: str
    direction: str
    snapshot_id: str | int
    step: int | None
    trajectory_id: str | int | None
    temperature: float
    units_style: str
    thermal_energy: float
    energy_a: float
    energy_b: float
    work: float


def _topology(frame: Frame, *, include_groups: bool = False):
    """Compare fixed atom order and all bonded tables, including their types."""
    identity = (
        "tag",
        "id",
        "type_id",
        "type",
        "atomic_number",
        "element",
        "mass",
        "charge",
    )

    if include_groups:
        identity += ("group_mask",)
    n_atoms = frame["atoms"].n_rows
    tables = {}
    for name in ("atoms", "bonds", "angles", "dihedrals", "impropers"):
        if name not in frame:
            continue
        block = frame[name]
        keys = (key for key in block if key in identity) if name == "atoms" else block
        columns = {}
        for key in keys:
            column = block[key]
            columns[key] = column.dtype, column.tobytes()
        tables[name] = columns
    return n_atoms, tables


def _validate_id(key, kind):
    if type(key) not in (str, int) or (isinstance(key, str) and not key.strip()):
        raise ValueError(f"provide a nonempty string or integer {kind} ID")


def _validate_snapshot(key, frame, source, style, seen, topology, reference):
    _validate_id(key, "snapshot")
    if key in seen:
        raise ValueError(f"duplicate snapshot ID {key!r} for {source}")
    seen.add(key)
    if frame.meta.get("units_style") != style:
        raise ValueError("declare the snapshot unit style with annotate to match the endpoints")
    current_reference = _reference(frame) if style == "lj" else None
    current = _topology(frame)
    if topology is None:
        topology = current
        reference = current_reference
    elif current_reference != reference:
        raise ValueError("snapshot LJ reference changed")
    elif current != topology:
        raise ValueError("snapshot atom identity or topology changed")
    return topology, reference


def _thermal_energy(style: str, temperature: float) -> float:
    kt = from_style(style).thermal_energy(temperature)
    if not isfinite(kt) or kt <= 0:
        raise ValueError("temperature must give a finite positive thermal energy")
    return kt


def _snapshot_energy(endpoint: Evaluate, frame: Frame) -> float:
    snapshot = frame.copy()
    if "energy" in snapshot.meta:
        del snapshot.meta["energy"]
    endpoint.run(snapshot)
    if "energy" not in snapshot.meta:
        raise ValueError("each endpoint must compute potential energy")
    return float(snapshot.meta["energy"])


@dataclass(frozen=True, slots=True)
class ReducedPotentialRecord:
    """One column of target energies (run units) and dimensionless reduced potentials."""

    source: str
    sample_id: str | int
    trajectory_id: str | int
    step: int | None
    state_ids: tuple[str, ...]
    temperatures: tuple[float, ...]
    units_style: str
    energies: tuple[float, ...]
    reduced_potentials: tuple[float, ...]


def reduced_potentials(
    states: Iterable[tuple[str, Evaluate, float]],
    samples: Iterable[tuple[str, str | int, Frame]],
) -> Iterator[ReducedPotentialRecord]:
    """Yield one ordered column of U_k(x)/(k_B T_k) per configuration.

    Provide at least two (label, Evaluate, temperature) targets, including
    any unsampled states. Use deterministic CPU drivers with fixed parameters,
    one unit style and a covering NeighborList for each pair Hamiltonian.
    Reuse one driver at several temperatures to evaluate it once per sample.

    Stream (source label, sample ID, Frame) triples with fixed atom order,
    topology and LJ reference. Annotate the units and set trajectory_id in
    metadata. Sample IDs must be unique within each source and trajectory.
    Evaluations run on copies. Only potential energy enters the result.
    """
    targets = tuple(states)
    if len(targets) < 2:
        raise ValueError("provide at least two target states")
    labels, drivers, temperatures = zip(*targets, strict=True)
    if not all(isinstance(label, str) and label.strip() for label in labels) or len(set(labels)) != len(labels):
        raise ValueError("provide distinct nonempty state labels")
    if not all(isinstance(driver, Evaluate) and driver.device == "cpu" for driver in drivers):
        raise ValueError("use CPU Evaluate drivers for all target states")
    style = drivers[0].units_style
    if any(driver.units_style != style for driver in drivers):
        raise ValueError("use the same unit style for all target states")
    temperatures = tuple(float(t) for t in temperatures)
    beta = tuple(1.0 / _thermal_energy(style, t) for t in temperatures)
    if not all(map(isfinite, beta)):
        raise ValueError("temperature must give a finite inverse thermal energy")

    # A temperature replica changes only the exponent (Shirts and Chodera, 2008).
    unique = {id(driver): driver for driver in drivers}
    keys = tuple(map(id, drivers))
    seen = {}
    topology = reference = None
    for source, key, frame in samples:
        if source not in labels:
            raise ValueError(f"unknown source state {source!r}")
        trajectory = frame.meta.get("trajectory_id")
        _validate_id(trajectory, "trajectory")
        step = frame.meta.get("step")
        if step is not None and type(step) is not int:
            raise ValueError("provide an integer step")
        if any(driver.units_style != style for driver in unique.values()):
            raise ValueError("target unit style changed during sampling")
        ids = seen.setdefault((source, trajectory), set())
        topology, reference = _validate_snapshot(key, frame, source, style, ids, topology, reference)
        values = {identity: _snapshot_energy(driver, frame) for identity, driver in unique.items()}
        energies = tuple(values[identity] for identity in keys)
        reduced = tuple(u * b for u, b in zip(energies, beta, strict=True))
        if not all(map(isfinite, energies)) or not all(map(isfinite, reduced)):
            raise ValueError("nonfinite target energy or reduced potential")
        yield ReducedPotentialRecord(source, key, trajectory, step, labels, temperatures, style, energies, reduced)


def bidirectional_work(
    a: Evaluate,
    b: Evaluate,
    samples_a: Iterable[tuple[str | int, Frame]],
    samples_b: Iterable[tuple[str | int, Frame]],
    *,
    temperature: float,
    endpoint_a: str = "A",
    endpoint_b: str = "B",
) -> Iterator[WorkRecord]:
    """Stream A→B then B→A work for fixed-topology (snapshot ID, Frame) pairs.

    Supply equilibrium snapshots at one temperature in the evaluators' unit
    style and with the same LJ reference, if any. IDs must be unique per source.
    Frame metadata step and trajectory_id are copied before evaluation.
    Harmonic endpoints share one read-only import. Other evaluators must
    write energy on their own copies of the snapshot.
    Any energy stored on the input is ignored.
    """
    if not all(isinstance(s, str) and s.strip() for s in (endpoint_a, endpoint_b)) or endpoint_a == endpoint_b:
        raise ValueError("provide distinct nonempty endpoint labels")
    style = a.units_style
    if a.device != b.device or style != b.units_style:
        raise ValueError("use the same device and unit style for both endpoints")
    kt = _thermal_energy(style, temperature)

    reference = None
    topology = None
    workspace = None
    revisions = None
    for source, direction, samples in (
        (endpoint_a, "forward", samples_a),
        (endpoint_b, "reverse", samples_b),
    ):
        seen = set()
        for key, frame in samples:
            topology, reference = _validate_snapshot(key, frame, source, style, seen, topology, reference)

            if type(a) is Evaluate and type(b) is Evaluate and a._harmonic_only and b._harmonic_only:
                for endpoint in (a, b):
                    if not endpoint._built:
                        endpoint.build()
                # Keep one validated topology per first endpoint. Revision
                # tokens identify the installed springs without retaining b.
                pair = a._spring_revision, b._spring_revision
                if pair != revisions:
                    revisions = pair
                    cached = a._work_cache
                    workspace = cached[2] if cached and cached[:2] == (pair, topology) else None
                if workspace is None:
                    workspace = _cpp._HarmonicEndpointWork() if a.device == "cuda" else _cpp._CpuHarmonicEndpointWork()
                ua, ub = a._cpp._endpoint_energies(b._cpp, frame, workspace)
                a._work_cache = pair, topology, workspace
            else:
                ua, ub = (_snapshot_energy(endpoint, frame) for endpoint in (a, b))
            work = (ub - ua if direction == "forward" else ua - ub) / kt
            if not all(map(isfinite, (ua, ub, work))):
                raise ValueError("nonfinite endpoint energy or reduced work")
            yield WorkRecord(
                endpoint_a,
                endpoint_b,
                source,
                direction,
                key,
                frame.meta.get("step"),
                frame.meta.get("trajectory_id"),
                temperature,
                style,
                kt,
                ua,
                ub,
                work,
            )


@dataclass(frozen=True, slots=True)
class TIRecord:
    """One thermodynamic integration sample, with both observables in run energy units."""

    sample_id: str | int
    lambda_: float
    state: str
    temperature: float
    units_style: str
    energy: float
    dU_dlambda: float


def ti_windows(
    term,
    neighbor,
    windows: Iterable[tuple[str, float, float, Iterable[tuple[str | int, Frame]]]],
    *,
    units: str | None = None,
) -> Iterator[TIRecord]:
    """Yield energy and analytic coupling derivative for one LJSoft or CoulSoft term.

    Supply a NeighborList covering the cutoff and windows of (state label,
    lambda_, temperature, samples). Each sample is an (ID, Frame) pair with
    a string or integer ID unique within its window. Annotate all Frames with
    the run style and keep topology, atom order and any LJ reference fixed.
    Couplings lie in [0, 1], excluding 1 for powers below 1.

    Each sample is evaluated only at its own coupling, in input order.
    The supplied term and Frames are unchanged. Average and integrate the
    derivatives externally.
    """
    from .potentials.pair import CoulSoft, LJSoft

    if not isinstance(term, (LJSoft, CoulSoft)):
        raise TypeError("expected LJSoft or CoulSoft")
    pair = term._unmounted_copy()
    driver = Evaluate(device="cpu", units=units)
    driver.set_neighbor(neighbor)
    driver.set_evaluator(pair)
    style = driver.units_style
    topology = reference = None
    for state, lambda_, temperature, samples in windows:
        if not isinstance(state, str) or not state.strip():
            raise ValueError("provide a nonempty state label")
        _thermal_energy(style, temperature)
        pair.set_lambda(lambda_)
        seen = set()
        for key, frame in samples:
            topology, reference = _validate_snapshot(key, frame, state, style, seen, topology, reference)
            energy = _snapshot_energy(driver, frame)
            derivative = pair.dU_dlambda()
            if not isfinite(energy) or not isfinite(derivative):
                raise ValueError("nonfinite window energy or coupling derivative")
            yield TIRecord(key, pair.lambda_, state, temperature, style, energy, derivative)


def solvation_windows(
    neighbor,
    windows: Iterable[Iterable[tuple[str | int, Frame]]],
    *,
    charge_grid: Iterable[float],
    lj_grid: Iterable[float],
    epsilon: float,
    sigma: float,
    sigma_c: float,
    cutoff: float,
    temperature: float,
    alpha: tuple[float, float] = (0.5, 0.5),
    power: tuple[float, float] = (2, 2),
    units: str | None = None,
) -> Iterator[Frame]:
    """Measure two-leg absolute solvation windows on equilibrium snapshots.

    Both grids run strictly from 1 to 0 (decouple charges then LJ), or from
    0 to 1 (hydrate in reverse). Supply one stream of (ID, Frame) per state,
    sharing the (0, 1) join. Keep the box, atom order, charges, tags and uint64
    group_mask (1 neutral solute, 2 solvent) fixed. Use a covering NeighborList.
    Each measurement requires all atoms on one rank. Domain-decomposed
    frames are unsupported.

    Uniform epsilon, sigma, sigma_c and cutoff use run units. The dimensionless
    alpha and power pairs are in charge, LJ order. No bonds, switching or tails.

    Each copy carries source forces, sample metadata and a solvation block of
    target couplings, SS/WW/SW and total energy, both partial derivatives in
    energy units and reduced potential u. Estimate free energies externally.
    """
    from itertools import pairwise

    import numpy as np
    from molpy import Block

    grids = tuple(map(float, charge_grid)), tuple(map(float, lj_grid))
    descending = grids[0][:1] == (1.0,)
    start, stop = (1, 0) if descending else (0, 1)
    for grid in grids:
        if (
            not grid
            or grid[0] != start
            or grid[-1] != stop
            or not all((b - a) * (stop - start) > 0 for a, b in pairwise(grid))
        ):
            raise ValueError("use strictly monotone complete [0, 1] grids in the same direction")
    charge, lj = grids
    states = (
        [(c, 1.0) for c in charge] + [(0.0, lam) for lam in lj[1:]]
        if descending
        else [(0.0, lam) for lam in lj] + [(c, 1.0) for c in charge[1:]]
    )
    if not isinstance(neighbor, _cpp.NeighborList):
        raise TypeError("supply a covering NeighborList")
    term = _cpp._PairSolvationWindows(epsilon, sigma, sigma_c, cutoff, states, alpha, power)
    driver = Evaluate(device="cpu", units=units).set_neighbor(neighbor).set_evaluator(term)
    style = driver.units_style
    kt = _thermal_energy(style, temperature)
    topology = reference = fixed = None
    indices = np.arange(len(states))
    couplings = np.asarray(states)
    for source, samples in zip(range(len(states)), windows, strict=True):
        seen = set()
        term.set_source(source)
        for key, frame in samples:
            atoms = frame["atoms"]
            for field in ("tag", "charge", "group_mask"):
                if field not in atoms:
                    raise ValueError(f"supply atoms.{field} for solvation windows")
            if any(name in frame and frame[name].n_rows for name in ("bonds", "angles", "dihedrals", "impropers")):
                raise ValueError("solvation windows do not support bonded topology")
            mask = atoms["group_mask"]
            if mask.dtype != np.uint64:
                raise ValueError("supply uint64 atoms.group_mask")
            if any(not np.isfinite(atoms[axis]).all() for axis in "xyz"):
                raise ValueError("supply finite coordinates")
            box = frame.box
            identity = mask.tobytes(), None if box is None else (box.matrix.tobytes(), box.pbc.tobytes())
            if fixed is not None and fixed != identity:
                raise ValueError("snapshot group membership or box changed")
            fixed = identity
            topology, reference = _validate_snapshot(key, frame, source, style, seen, topology, reference)
            snapshot = frame.copy()
            if "energy" in snapshot.meta:
                del snapshot.meta["energy"]
            driver.run(snapshot)
            values = np.asarray(term.results)
            reduced = values[:, 3] / kt
            if (
                not np.isfinite(reduced).all()
                or not isfinite(snapshot.meta["energy"])
                or any(not np.isfinite(snapshot["atoms"]["f" + axis]).all() for axis in "xyz")
            ):
                raise ValueError("nonfinite solvation output")
            block = Block()
            block.insert("state", indices)
            block.insert("c", couplings[:, 0].copy())
            block.insert("l", couplings[:, 1].copy())
            for name, column in zip(("ss", "ww", "sw", "energy", "dU_dc", "dU_dl"), values.T, strict=True):
                block.insert(name, column.copy())
            block.insert("u", reduced)
            snapshot["solvation"] = block
            snapshot.meta["source_index"] = source
            snapshot.meta["sample_id"] = key
            snapshot.meta["direction"] = "decouple" if descending else "hydrate"
            snapshot.meta["temperature"] = float(temperature)
            snapshot.meta["thermal_energy"] = kt
            yield snapshot
