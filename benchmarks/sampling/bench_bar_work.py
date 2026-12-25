"""Bidirectional work for a harmonic dimer with an analytic reference."""

from benchmarks.framework.provenance import file_hash
from benchmarks.framework.specification import Check, Method, Participant, Row, System


def oscillator_frame(positions):
    """One independent bond per consecutive pair of atoms, distances in Å."""
    import molpy
    import numpy as np

    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.cube(128.0)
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
    bonds.insert("type_id", np.ones_like(i))
    frame["bonds"] = bonds
    return frame


def measure(row, system, participant, threads):
    import atomiverse as av
    from atomiverse._binding import require_cpp
    from atomiverse.sampling import bidirectional_work

    endpoints = [
        av.Evaluate(participant.backend, units="real").set_evaluator(
            av.BondHarmonic([0.0, k], [0.0, 0.0])
        )
        for k in row.model["K"]
    ]
    forward = oscillator_frame(system.positions_angstrom)
    reverse = oscillator_frame(row.model["reverse_positions_angstrom"])
    metadata = {"binary_sha256": file_hash(require_cpp().__file__)}

    def run():
        records = list(
            bidirectional_work(
                *endpoints,
                [("left", forward)],
                [("right", reverse)],
                temperature=row.model["temperature"],
            )
        )
        return {
            "observables": {
                name: [getattr(record, name) for record in records]
                for name in ("energy_a", "energy_b", "work")
            },
            "metadata": metadata,
        }

    return run


def closed_form(row, system, participant, threads):
    from math import dist

    def run():
        distances = (
            dist(*system.positions_angstrom),
            dist(*row.model["reverse_positions_angstrom"]),
        )
        ka, kb = row.model["K"]
        a = [ka * r**2 for r in distances]
        b = [kb * r**2 for r in distances]
        # Exact SI molar gas constant in kcal/(mol K).
        kt = 1.380649e-23 * 6.02214076e23 / 4184 * row.model["temperature"]
        return {
            "observables": {
                "energy_a": a,
                "energy_b": b,
                "work": [(b[0] - a[0]) / kt, (a[1] - b[1]) / kt],
            },
            "metadata": {"reference": "harmonic oscillator"},
        }

    return run


_MODULE = "benchmarks.sampling.bench_bar_work"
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
                "K": [0.5, 1.0],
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
            participants=[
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
            ],
            reference="analytic",
            checks=[
                Check(
                    observable=name,
                    unit="1" if name == "work" else "kcal/mol",
                    atol=0,
                    rtol=1e-9,
                    justification="FP64 nonzero harmonic dimer values",
                )
                for name in ("energy_a", "energy_b", "work")
            ],
        )
    ],
)
