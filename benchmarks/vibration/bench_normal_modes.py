"""Signed normal modes and invariant subspaces from exact spring curvatures."""

import json

import numpy as np

from benchmarks.framework.provenance import file_hash
from benchmarks.framework.specification import Check, Method, Participant, Row, System
from regressions.response.vibrations.check_fd_hessian import (
    HERE,
    check_modes,
    curvature,
    spectrum,
    spring_pins,
    wavenumber,
)

CASES = {c["id"]: c for c in json.loads((HERE / "fd_hessian.json").read_text())}


def analytic(row, system, participant, threads):
    case = CASES[system.id]

    def run():
        groups = spectrum(
            np.asarray(system.positions_angstrom), np.asarray(case["mass"]), case["k"]
        )
        frequencies = [
            float(wavenumber(value))
            for value, basis in groups
            for _ in range(basis.shape[1])
        ]
        return {
            "observables": {
                "counts": [
                    len(frequencies),
                    sum(f < 0 for f in frequencies),
                    int(len(case["Z"]) == 2),
                ],
                "projector_error": 0.0,
                "frequencies": frequencies,
            },
            "metadata": {"oracle": "analytic harmonic springs, CODATA 2014"},
        }

    return run


def evaluate(row, system, participant, threads):
    from regressions.response.vibrations.check_cartesian import molecular_frame
    from atomiverse._binding import require_cpp
    from atomiverse.vibration import Hessian

    digest = file_hash(require_cpp().__file__)
    case = CASES[system.id]
    exact, bound = curvature(case)
    pins = spring_pins()[system.id]

    def run():
        frame = molecular_frame(system.atomic_numbers, system.positions_angstrom)
        result = Hessian(device=participant.backend).run_from_cartesian(frame, exact)
        freq, modes = result.frequencies, result.normal_modes
        _, error = check_modes(
            case, pins, result.hessian, freq, modes, exact, bound, precomputed=True
        )
        return {
            "observables": {
                "counts": [freq.size, result.n_imaginary, int(result.is_linear)],
                "projector_error": error,
                "frequencies": freq.tolist(),
            },
            "metadata": {"binary_sha256": digest, "normal_modes": modes.tolist()},
        }

    return run


# The atom has a (3, 0) basis. Check its shape in check_modes and compare
# counts and projector error without asking the framework to grade an empty array.
SPEC = Method(
    id="normal-modes",
    rows=[
        Row(
            id=f"normal-modes.{kind}",
            capability="normal-modes",
            label=f"Projected spring modes ({kind})",
            task="normal-modes",
            model={
                "curvature": "exact harmonic springs in eV/Å²",
                "masses": "IUPAC 2013",
            },
            systems=[
                System(
                    id=name,
                    label=name,
                    atomic_numbers=case["Z"],
                    positions_angstrom=case["xyz"],
                    spin=sum(case["Z"]) % 2,
                    tiers=["smoke", "acceptance"],
                )
                for name, case in CASES.items()
                if (len(case["Z"]) == 1) == (kind == "atom")
            ],
            participants=[
                Participant(
                    id="atv.cpu",
                    engine="atomiverse",
                    backend="cpu",
                    role="atv",
                    required=True,
                    entrypoint="benchmarks.vibration.bench_normal_modes:evaluate",
                ),
                Participant(
                    id="atv.cuda",
                    engine="atomiverse",
                    backend="cuda",
                    cpu_reference="atv.cpu",
                    role="atv",
                    entrypoint="benchmarks.vibration.bench_normal_modes:evaluate",
                ),
                Participant(
                    id="springs.cpu",
                    engine="analytic",
                    backend="cpu",
                    role="oracle",
                    required=True,
                    entrypoint="benchmarks.vibration.bench_normal_modes:analytic",
                ),
            ],
            reference="springs.cpu",
            checks=[
                Check(
                    observable="counts",
                    unit="1",
                    atol=0,
                    justification="Mode count, imaginary count and linearity flag.",
                ),
                Check(
                    observable="projector_error",
                    unit="1",
                    atol=1e-7,
                    justification="Maximum spectral norm over distinct eigenspaces.",
                ),
            ]
            + (
                []
                if kind == "atom"
                else [
                    Check(
                        observable="frequencies",
                        unit="cm^-1",
                        atol=0,
                        rtol=1e-6,
                        justification="All signed stretch and strain frequencies in ascending order.",
                    ),
                ]
            ),
        )
        for kind in ("molecular", "atom")
    ],
)
