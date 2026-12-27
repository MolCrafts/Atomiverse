"""Bidirectional work for harmonic dimers with an analytic reference."""

from benchmarks.framework.provenance import file_hash
from benchmarks.framework.specification import Check, Method, Participant, Row, System

_OBSERVABLES = ("energy_a", "energy_b", "work")
_R_KCAL_PER_MOL_K = 1.380649e-23 * 6.02214076e23 / 4184


def oscillator_frame(positions, *, side=128.0, types=1):
    """One independent bond per consecutive pair of atoms, distances in Å."""
    import molpy
    import numpy as np

    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.cube(side)
    atoms = molpy.Block()
    for key, values in zip("xyz", np.asarray(positions, dtype=float).T):
        atoms.insert(key, values.copy())
    atoms.insert("mass", np.ones(len(positions)))
    atoms.insert("type_id", np.ones(len(positions), dtype=np.uint32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    i = np.arange(0, len(positions), 2, dtype=np.uint32)
    bonds.insert("atomi", i)
    bonds.insert("atomj", i + 1)
    bonds.insert("type_id", 1 + (i // 2) % types)
    frame["bonds"] = bonds
    return frame


def _snapshots(row, system):
    """Expand the dimer template only when running the selected benchmark."""
    import numpy as np

    model = row.model
    if "copies" not in model:
        return [[system.positions_angstrom], [model["reverse_positions_angstrom"]]]

    rng = np.random.default_rng(model["seed"])
    count = model["copies"]
    # U = K r², so each Cartesian displacement has variance RT/(2K).
    kt = _R_KCAL_PER_MOL_K * model["temperature"]
    samples = []
    for table in model["K"]:
        sigma = np.sqrt(kt / (2 * np.resize(table, count)))
        group = []
        for _ in range(model["snapshots_per_source"]):
            xyz = np.empty((count * len(system.atomic_numbers), 3))
            xyz[::2] = rng.uniform(0, model["side"], (count, 3))
            xyz[1::2] = xyz[::2] + rng.normal(size=(count, 3)) * sigma[:, None]
            group.append(xyz % model["side"])
        samples.append(group)
    return samples


def measure(row, system, participant, threads):
    import atomiverse as av
    from atomiverse._binding import require_cpp
    from atomiverse.sampling import bidirectional_work

    endpoints = []
    samples = []
    for table, group in zip(row.model["K"], _snapshots(row, system), strict=True):
        bond = av.BondHarmonic([0.0, *table], [0.0] * (len(table) + 1))
        endpoints.append(
            av.Evaluate(participant.backend, units="real").set_evaluator(bond)
        )
        samples.append(
            [
                (i, oscillator_frame(xyz, side=row.model["side"], types=len(table)))
                for i, xyz in enumerate(group)
            ]
        )
    metadata = {"binary_sha256": file_hash(require_cpp().__file__)}

    def run():
        records = list(
            bidirectional_work(
                *endpoints,
                *samples,
                temperature=row.model["temperature"],
            )
        )
        return {
            "observables": {
                name: [getattr(record, name) for record in records]
                for name in _OBSERVABLES
            },
            "metadata": metadata,
        }

    return run


def closed_form(row, system, participant, threads):
    import numpy as np

    forward, reverse = _snapshots(row, system)
    side = row.model["side"]

    def run():
        a, b = [], []
        for positions in forward + reverse:
            xyz = np.asarray(positions)
            delta = xyz[1::2] - xyz[::2]
            delta -= side * np.rint(delta / side)
            r2 = np.sum(delta**2, axis=1)
            for energies, table in zip((a, b), row.model["K"], strict=True):
                energies.append(float(np.sum(np.resize(table, len(r2)) * r2)))
        kt = _R_KCAL_PER_MOL_K * row.model["temperature"]
        return {
            "observables": {
                "energy_a": a,
                "energy_b": b,
                "work": [
                    (ub - ua if i < len(forward) else ua - ub) / kt
                    for i, (ua, ub) in enumerate(zip(a, b, strict=True))
                ],
            },
            "metadata": {"reference": "harmonic oscillator"},
        }

    return run


_MODULE = "benchmarks.sampling.bench_bar_work"
_PARTICIPANTS = [
    Participant(
        id="analytic",
        engine="closed_form",
        role="oracle",
        backend="cpu",
        entrypoint=f"{_MODULE}:closed_form",
        required=True,
    ),
    Participant(
        id="atv.cpu",
        engine="atomiverse",
        role="atv",
        backend="cpu",
        entrypoint=f"{_MODULE}:measure",
        required=True,
    ),
    Participant(
        id="atv.cuda",
        engine="atomiverse",
        role="atv",
        backend="cuda",
        entrypoint=f"{_MODULE}:measure",
        cpu_reference="atv.cpu",
    ),
]
_CHECKS = [
    Check(
        observable=name,
        unit="1" if name == "work" else "kcal/mol",
        atol=0,
        rtol=1e-9,
        justification="FP64 nonzero harmonic endpoint values",
    )
    for name in _OBSERVABLES
]
SPEC = Method(
    id="bar_work",
    rows=[
        Row(
            id="sampling.bar.harmonic",
            capability="sampling.bar.work",
            label="Harmonic dimer endpoint work",
            task="work",
            model={
                "reverse_positions_angstrom": [[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]],
                "K": [[0.5], [1.0]],
                "side": 128.0,
                "temperature": 300.0,
                "comparison_class": "numerical_only",
            },
            systems=[
                System(
                    id="dimer",
                    label="Harmonic dimer",
                    atomic_numbers=[1, 1],
                    positions_angstrom=[[1.0, 1.0, 1.0], [2.25, 1.0, 1.0]],
                )
            ],
            participants=_PARTICIPANTS,
            reference="analytic",
            checks=_CHECKS,
        ),
        Row(
            id="sampling.bar.bulk",
            capability="sampling.bar.work",
            label="50,000 atoms in 25,000 independent harmonic dimers",
            task="work",
            model={
                "copies": 25000,
                "snapshots_per_source": 2,
                "seed": 721,
                "side": 84.0,
                "K": [[0.5, 0.75], [1.0, 1.25]],
                "temperature": 300.0,
                "comparison_class": "numerical_only",
            },
            systems=[
                System(
                    id="bulk",
                    label="Dimer template for a periodic two-type ensemble",
                    atomic_numbers=[1, 1],
                    positions_angstrom=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    tiers=["performance"],
                )
            ],
            participants=_PARTICIPANTS,
            reference="analytic",
            checks=_CHECKS,
        ),
    ],
)
