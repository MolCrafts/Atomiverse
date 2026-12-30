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
