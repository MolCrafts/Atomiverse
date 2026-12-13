"""Replay the periodic benchmark participant against fresh capture.py records."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.periodic.adapters import atv_adapter
from benchmarks.periodic.bench_pw import SPEC
from benchmarks.periodic.cases import _fixture


def components(value):
    if isinstance(value, list):
        for entry in value:
            yield from components(entry)
    else:
        yield value


def main(path, backend):
    row = next(item for item in SPEC.rows if item.id == "pw.d2-dispersion.pbe")
    participant = next(item for item in row.participants if item.id == f"atv.{backend}")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    pins = {item["sample"]: item for item in records if "sample" in item}
    errors = {}
    failed = False
    with path.open("a") as stream:
        for name in ("on", "off", "scaled", "short", "long", "self", "below", "warm"):
            pin = pins[name]
            deck = Path(__file__).resolve().with_name(pin["case"] + ".in")
            system, geometry = _fixture("pw", "d2-dispersion", deck, 0)
            if (geometry["oracle_input_sha256"] != pin["input_sha256"]
                    or geometry["oracle_assets"] != pin["assets"]):
                raise ValueError("Deck or potential changed after capture")
            model = {**row.model, **geometry}
            if "london_d2" not in geometry:
                model.pop("london_d2")
            run = atv_adapter(row.model_copy(update={"model": model}), system, participant, 8)
            start = time.perf_counter()
            actual = run()["observables"]
            elapsed = time.perf_counter() - start
            errors[name] = {}
            for check in row.checks:
                key = check.observable
                diff = [value - ref for value, ref in zip(
                    components(actual[key]), components(pin[key]), strict=True)]
                errors[name][key] = diff
                failed |= max(map(abs, diff)) > check.atol
            line = json.dumps({backend: name, "seconds": elapsed, **actual,
                               "max_errors": {key: max(map(abs, diff))
                                              for key, diff in errors[name].items()}}, allow_nan=False)
            print(line, flush=True)
            print(line, file=stream, flush=True)
        for name, error in errors.items():
            delta = {key: max(abs(value - baseline) for value, baseline in zip(
                diff, errors["off"][key], strict=True)) for key, diff in error.items()}
            failed |= (delta["energy_hartree"] > 1e-8 or delta["forces_hartree_per_bohr"] > 1e-8
                       or delta["stress"] > 1.1e-6)
            line = json.dumps({"minus_off": name, "max_errors": delta})
            print(line)
            print(line, file=stream)
    if failed:
        raise SystemExit("PW D2 accuracy failure")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "cpu")
