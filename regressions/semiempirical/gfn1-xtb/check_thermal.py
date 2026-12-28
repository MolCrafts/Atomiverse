"""Compare public GFN1 thermal results with xtb."""

import json
import math
import subprocess
import sys
from pathlib import Path


def check(pin, row):
    a, *values = map(float, row.split()[1:])
    n = len(pin["Z"])
    forces = values[: 3 * n]

    def gate(label, x, y, tolerance):
        if not abs(x - y) <= tolerance:
            raise ValueError(
                (pin["case"], pin["temperature_K"], label, x, y, tolerance)
            )

    gate("free energy", a, pin["free_energy_Eh"] * 27.211386245988, 1e-4)
    for i, (f, g) in enumerate(zip(forces, pin["gradient_Eh_bohr"], strict=True)):
        gate(f"force {i}", f, -g * 27.211386245988 * 1.8897261245650618, 1e-4)
    if pin["uhf"]:
        gate("A [Eh]", a / 27.211386245988, pin["free_energy_Eh"], 1e-7)
        for i, (f, g) in enumerate(zip(forces, pin["gradient_Eh_bohr"], strict=True)):
            gate(f"F {i} [Eh/Bohr]", f / (27.211386245988 * 1.8897261245650618), -g, 1e-6)
    if pin["temperature_K"] == 0:
        if pin["case"] == "ch4":
            gate("6.8.0 energy", a, pin["free_energy_Eh"] * 27.211386245988, 2e-11)
            gate("6.7.1 energy", a, -4.274232224875 * 27.211386245988, 0.020)
        elif pin["case"] == "h2o":
            gate("6.7.1 energy", a, -5.768641651774 * 27.211386245988, 0.005)
            gate("6.7.1 O x", forces[0], 0.175295563850, 0.005)
            gate("6.7.1 H2 y", forces[7], -0.096212437395, 0.005)
    if len(values) != 4 * n + len(pin["occupations"]) + 4:
        raise ValueError("incomplete GFN1 result")
    occ = values[3 * n : 3 * n + len(pin["occupations"])]
    charges = values[3 * n + len(occ) : -4]
    trace, entropy, internal, residual = values[-4:]
    for key, vector in (("occupations", occ), ("charges", charges)):
        for i, (x, y) in enumerate(zip(vector, pin[key], strict=True)):
            gate(f"{key} {i}", x, y, 1e-6 if pin["uhf"] and key == "charges" else 1e-5)
    ne = round(sum(pin["occupations"]))
    gate("count", sum(occ), ne, 1e-9)
    gate("trace", trace, ne, 1e-9)
    if not 0 <= residual < 1e-11:
        raise ValueError(("invalid SCC residual", residual))
    if not math.isfinite(entropy) or entropy < 0:
        raise ValueError("invalid entropy")

    def binary_entropy(f):
        return -sum(x * math.log(x) for x in (f, 1 - f) if x > 0)

    expected = 2 * sum(binary_entropy(x / 2) for x in pin["occupations"])
    bound = 2 * len(occ) * binary_entropy(0.5e-5)
    if pin["uhf"] and pin["temperature_K"] > 0.1:
        # xtb reports spin sums, from which separate entropies cannot be recovered.
        gate("charge", sum(charges), pin["charge"], 1e-9)
        kt = 3.166808578545117e-6 * 27.211386245988 * pin["temperature_K"]
        gate("U=A+TS", internal, a + kt * entropy, 1e-10)
        return
    if pin["uhf"]:
        pairs = (ne - pin["uhf"]) // 2
        if occ != [2] * pairs + [1] * pin["uhf"] + [0] * (len(occ) - pairs - pin["uhf"]):
            raise ValueError("incorrect integer filling")
        expected = bound = 0
    gate("entropy", entropy, expected, bound)
    kt = 8.617333262145179e-5 * pin["temperature_K"]
    gate("U=A+TS", internal, a + kt * entropy, 1e-10)
    gate(
        "internal",
        internal,
        pin["free_energy_Eh"] * 27.211386245988 + kt * expected,
        1e-4 + kt * bound,
    )


if __name__ == "__main__":
    pins = [
        json.loads(line)
        for line in Path(__file__)
        .with_name("thermal-pins.jsonl")
        .read_text()
        .splitlines()
    ]
    if len(pins) != 16:
        raise ValueError("incomplete thermal pin archive")

    def replay(client):
        if client == "-":
            output = sys.stdin
        else:
            lines = []
            for p in pins:
                lines.append(f"{len(p['Z'])} {p['temperature_K']}")
                for i, z in enumerate(p["Z"]):
                    lines.append(
                        " ".join(map(str, [z, *p["xyz_A"][3 * i : 3 * i + 3]]))
                    )
            output = subprocess.check_output(
                [client], input="\n".join(lines) + "\n", text=True
            ).splitlines()
        return [r for r in output if r.startswith("GFN1 ")]

    rows = replay(sys.argv[1])
    reference = replay(sys.argv[2]) if len(sys.argv) == 3 else None
    if reference is not None and len(reference) != len(pins):
        raise ValueError("incomplete CPU replay")
    for i, (pin, row) in enumerate(zip(pins, rows, strict=True)):
        check(pin, row)
        if reference is not None:
            check(pin, reference[i])
            count = 1 + 3 * len(pin["Z"])
            for j, (x, y) in enumerate(
                zip(
                    map(float, row.split()[1 : count + 1]),
                    map(float, reference[i].split()[1 : count + 1]),
                    strict=True,
                )
            ):
                if not abs(x - y) <= 1e-9 * abs(y):
                    raise ValueError(
                        (pin["case"], pin["temperature_K"], "parity", j, x, y)
                    )
        print(pin["program"], pin["case"], pin["temperature_K"], "passed")
