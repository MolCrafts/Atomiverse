"""Compare the standalone MP1 measurements with a complete QE capture."""

import argparse
import hashlib
import json
import math
from pathlib import Path


DECKS = Path(__file__).resolve().parents[2] / "regressions/pw/mp1-stress"


def read_measurement(path):
    row, = (line for line in path.read_text().splitlines() if line.startswith("MP1 "))
    values = [float(value) for value in row.split()[1:]]
    if len(values) < 9 or not all(map(math.isfinite, values)):
        raise ValueError(f"Incomplete or nonfinite measurement: {path}")
    return values


def compare(values, mode, energy, stress, forces):
    if mode == "rotate":
        stress = [stress[index] for index in (1, 2, 0, 5, 3, 4)]
        forces = [row[1:] + row[:1] for row in forces]
    errors = {"stress": [abs(got - ref) for got, ref in zip(values[3:9], stress, strict=True)]}
    if mode != "fd":
        errors["energy"] = [abs(values[0] - energy)]
    if mode not in ("stress", "fd"):
        expected = [component for row in forces for component in row]
        errors["forces"] = [abs(got - ref) for got, ref in zip(values[9:], expected, strict=True)]
    limits = {"energy": 1e-5, "forces": 1e-4, "stress": 2e-3}
    ok = all(error <= limits[key] for key, row in errors.items() for error in row)
    return {"errors": errors, "ok": ok}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--pins", type=Path, default=DECKS / "qe_pins.jsonl")
    args = parser.parse_args()
    decks = {deck.stem: deck for deck in DECKS.glob("*.in")}
    failed = False
    for line in args.pins.read_text().splitlines():
        pin = json.loads(line)
        name = pin["case"]
        deck = decks.pop(name)
        potential = deck.parent / deck.read_text().split("ATOMIC_SPECIES\n")[1].split()[2]
        for path, key in ((deck, "input_sha256"), (potential, "potential_sha256")):
            if hashlib.sha256(path.read_bytes()).hexdigest() != pin[key]:
                raise ValueError(f"Stale pin for {path}")
        modes = ["combined"]
        if name in ("si2-rks-pbesol-full", "h3-uks-pbe-gamma"):
            modes.extend(("rotate", "stress", "fd", "mpi"))
        references = {"qe": (pin["energy_ry"] / 2, pin["stress_voigt_ev_ang3"],
                             [[value / 2 for value in row] for row in pin["forces_ry_bohr"]])}
        for mode in modes:
            result = {"case": name, "mode": mode}
            try:
                values = read_measurement(args.logs / f"{name}.{mode}")
                for source, reference in references.items():
                    result[source] = compare(values, mode, *reference)
                result["ok"] = all(result[key]["ok"] for key in references)
                if mode != "fd":
                    result.update(entropy_energy_ry=values[1], magnetization=values[2])
                if mode == "combined":
                    references["serial"] = (values[0], values[3:9],
                                            [values[pos:pos + 3] for pos in range(9, len(values), 3)])
            except (OSError, ValueError) as error:
                result.update(ok=False, error=str(error))
            print(json.dumps(result, allow_nan=False))
            failed |= not result["ok"]
    if decks:
        raise ValueError(f"Missing pins: {sorted(decks)}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
