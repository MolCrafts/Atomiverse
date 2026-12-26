"""Isolated PBE-D3(0) through the public Evaluate client and simple-dftd3."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from benchmarks.framework.provenance import file_hash
from benchmarks.framework.specification import Check, Method, Participant, Row
from benchmarks.scf.hf import eight_water_chain, systems
from tools.pyscf_oracle.pin_molecular_d3_zero import pin


def evaluate(row, system, participant, threads):
    """One process invocation per sample, including setup and teardown."""
    binary = shutil.which(
        "d3_evaluate_cuda" if participant.backend == "cuda" else "d3_evaluate"
    )
    if not binary:
        raise FileNotFoundError("Put the molecular-d3-zero Evaluate client on PATH")
    digest = file_hash(binary)
    data = [str(len(system.atomic_numbers))]
    for z, xyz in zip(system.atomic_numbers, system.positions_angstrom, strict=True):
        data.append(" ".join(map(str, (z, *xyz))))
    geometry = "\n".join(data) + "\n"
    args = ["bj"] if row.model["damping"] == "bj" else []

    def run():
        output = subprocess.check_output(
            [binary, *args, "single"],
            input=geometry,
            text=True,
            env={**os.environ, "ATV_LOG_LEVEL": "off"},
        )
        energy, *forces = json.loads(output)
        if len(forces) != 3 * len(system.atomic_numbers):
            raise ValueError("Incomplete Evaluate forces")
        return {
            "observables": {
                "energy_hartree": energy,
                "forces_hartree_per_bohr": [
                    forces[i : i + 3] for i in range(0, len(forces), 3)
                ],
            },
            "metadata": {"binary_sha256": digest},
        }

    return run


def oracle(row, system, participant, threads):
    binary = shutil.which("s-dftd3")
    if not binary:
        raise FileNotFoundError("Put simple-dftd3 1.7.0 on PATH")
    digest = file_hash(binary)
    symbols = {1: "H", 8: "O"}
    data = [str(len(system.atomic_numbers)), system.label]
    for z, xyz in zip(system.atomic_numbers, system.positions_angstrom, strict=True):
        data.append(" ".join(map(str, (symbols[z], *xyz))))

    def run():
        with tempfile.TemporaryDirectory() as work:
            deck = Path(work) / "water.xyz"
            deck.write_text("\n".join(data) + "\n")
            record = pin(deck, damping=row.model["damping"])
        return {
            "observables": {
                "energy_hartree": record["energy"],
                "forces_hartree_per_bohr": [
                    [-g for g in v] for v in record["gradient"]
                ],
            },
            "metadata": {"binary_sha256": digest, "version": record["version"]},
        }

    return run


water = systems("water")[0]
water.tiers.insert(0, "smoke")

SPEC = Method(
    id="d3zero",
    rows=[
        Row(
            id="d3zero.pbe.forces",
            capability="dft.d3zero.forces",
            label="PBE-D3(0) molecular correction",
            task="forces",
            model={
                "functional": "PBE",
                "damping": "zero",
                "atm": False,
                "cn_cutoff_bohr": 40,
                "pair_cutoff_bohr": 60,
            },
            systems=[water, eight_water_chain()],
            participants=[
                Participant(
                    id="atv.cpu",
                    engine="atomiverse",
                    backend="cpu",
                    role="atv",
                    required=True,
                    entrypoint="benchmarks.scf.bench_d3_zero:evaluate",
                ),
                Participant(
                    id="atv.cuda",
                    engine="atomiverse",
                    backend="cuda",
                    cpu_reference="atv.cpu",
                    role="atv",
                    entrypoint="benchmarks.scf.bench_d3_zero:evaluate",
                ),
                Participant(
                    id="dftd3.cpu",
                    engine="simple-dftd3",
                    backend="cpu",
                    role="oracle",
                    required=True,
                    entrypoint="benchmarks.scf.bench_d3_zero:oracle",
                ),
            ],
            reference="dftd3.cpu",
            checks=[
                Check(
                    observable="energy_hartree",
                    unit="Ha",
                    atol=1e-8,
                    justification="Isolated two-body energy against simple-dftd3 1.7.0.",
                ),
                Check(
                    observable="forces_hartree_per_bohr",
                    unit="Ha/Bohr",
                    atol=1e-6,
                    justification="All components against the negative analytic gradient.",
                ),
            ],
        )
    ],
)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
