"""Replay the periodic benchmark participant against fresh capture.py records."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.periodic.adapters import atv_adapter
from benchmarks.periodic.d2 import d2_row


def components(value):
    if isinstance(value, list):
        for entry in value:
            yield from components(entry)
    else:
        yield value


def main(path, backend):
    os.environ.update(OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    cpu = {item["cpu"]: item for item in records if "cpu" in item}
    pins = {item["sample"]: item for item in records if "sample" in item}
    errors = {}
    failed = False
    with path.open("a") as stream:
        for name in ("on", "off", "scaled", "short", "long", "self", "below", "warm",
                     "sic-on", "sic-off", "sic-warm"):
            pin = pins[name]
            deck = Path(__file__).resolve().with_name(name.replace("warm", "on") + ".in")
            row = d2_row(deck)
            participant = next(item for item in row.participants if item.id == f"atv.{backend}")
            if (row.model["oracle_input_sha256"] != pin["input_sha256"]
                    or row.model["oracle_assets"] != pin["assets"]):
                raise ValueError("Deck or potential changed after capture")
            result = atv_adapter(row, row.systems[0], participant, 8)()
            elapsed = result["metadata"]["process_seconds"]
            actual = result["observables"]
            cpu_errors = {}
            errors[name] = {}
            for check in row.checks:
                key = check.observable
                diff = [value - ref for value, ref in zip(
                    components(actual[key]), components(pin[key]), strict=True)]
                errors[name][key] = diff
                failed |= max(map(abs, diff)) > check.atol
                if backend == "cuda":
                    cpu_errors[key] = max(abs(value - ref) for value, ref in zip(
                        components(actual[key]), components(cpu[name][key]), strict=True))
                    failed |= cpu_errors[key] > check.atol
            line = json.dumps({backend: name, "seconds": elapsed, **actual,
                               "iterations": result["metadata"]["iterations"],
                               "cpu_errors": cpu_errors,
                               "max_errors": {key: max(map(abs, diff))
                                              for key, diff in errors[name].items()}}, allow_nan=False)
            print(line, flush=True)
            print(line, file=stream, flush=True)
        for name, error in errors.items():
            baseline_name = "sic-off" if name.startswith("sic-") else "off"
            delta = {key: max(abs(value - baseline) for value, baseline in zip(
                diff, errors[baseline_name][key], strict=True)) for key, diff in error.items()}
            failed |= (delta["energy_hartree"] > 1e-8 or delta["forces_hartree_per_bohr"] > 1e-8
                       or delta["stress"] > 1.1e-6)
            line = json.dumps({"backend": backend, "minus_off": name, "max_errors": delta})
            print(line)
            print(line, file=stream)
    if failed:
        raise SystemExit("PW D2 accuracy failure")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "cpu")
