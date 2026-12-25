"""Run paired QE local-functional decks and archive their printed observables."""

import argparse
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.periodic.adapters import check_qe_xc, qe_observables
from benchmarks.periodic.cases import ROOT, method_spec
from tools.qe_oracle.pin_pbe_family import number, one, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run"])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--pw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    rows = {
        Path(r.model["oracle_input"]).parent.name: r
        for r in method_spec("pw").rows
        if r.model["xc"] in {"PZ81", "LSDA"}
    }
    binary = args.pw.resolve()
    binary_hash = sha256(binary)

    def pin(case):
        row = rows[case]
        model = row.model
        source = args.inputs / case / "input.in"
        output = source.with_name("qe.out")
        if sha256(source) != sha256(ROOT / model["oracle_input"]):
            raise ValueError(f"Deck mismatch for {case}")
        with TemporaryDirectory() as scratch:
            for path in [source, *(ROOT / name for name in model["oracle_assets"])]:
                shutil.copyfile(path, Path(scratch) / path.name)
            with output.open("w") as stdout:
                subprocess.run(
                    [binary, "-in", source.name],
                    cwd=scratch,
                    stdout=stdout,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        text = output.read_text()
        identity = check_qe_xc(text, model["xc"])
        version, observed = qe_observables(
            text, row.systems[0], fermi_dirac=model["fermi_dirac"]
        )
        electrons = number(
            one(r"number of electrons\s*=\s*(\S+)", text, "electron count")
        )
        grids = re.findall(r"FFT dimensions:\s*\(([^)]+)\)", text)
        if not grids or any(
            list(map(int, g.split(","))) != model["fft_grid"] for g in grids
        ):
            raise ValueError(f"Unexpected grid in {case}")
        if version != "7.6" or electrons != model["expected_electrons"]:
            raise ValueError(f"Unexpected version or electron count in {case}")
        record = dict(
            case=case,
            qe=version,
            xc=identity,
            fft_grid=model["fft_grid"],
            electrons=electrons,
            pw_sha256=binary_hash,
            input_sha256=sha256(source),
            output_sha256=sha256(output),
            assets=model["oracle_assets"],
            **observed,
        )
        print(json.dumps(record))
        return record

    with ThreadPoolExecutor() as pool:
        records = list(pool.map(pin, dict.fromkeys(args.cases)))
    energies = {r["case"]: r["energy_hartree"] for r in records}
    for case, energy in energies.items():
        control = case.removesuffix("-pz") + "-vwn"
        if control in energies and abs(energy - energies[control]) <= 2e-5:
            raise ValueError(f"Indistinguishable control for {case}")
    args.output.write_text("".join(json.dumps(r) + "\n" for r in records))


if __name__ == "__main__":
    main()
