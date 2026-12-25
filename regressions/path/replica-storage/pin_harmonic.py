"""Evaluate the closed forms in REFERENCE.md independently of the engine."""

import json
import platform
import sys
from fractions import Fraction
from pathlib import Path

inputs = json.loads(Path(sys.argv[1]).read_text())
u = inputs["direction"]
provenance = {"python": platform.python_version(), "formula": "harmonic-band-v1"}

for case, spec in inputs["cases"].items():
    identity = case == "identity"
    relax = case in ("relax", "budget", "backslide")
    for s in range(spec["evaluations"]):
        for i, start in enumerate(inputs["linear"]):
            parameter = inputs["parameters"][i] if identity else i / 4
            q = Fraction(inputs["identity"] if identity else start)
            endpoint = i in (0, 4)
            if relax and not endpoint:
                q = 1 + (q - 1) / 2 ** min(s, 2)
            if s and i == 2:
                if case in ("interior", "identity"):
                    q = Fraction(inputs["perturbed"])
                elif case == "backslide":
                    q = 1 + Fraction(1, 2 ** (s - 1))

            d = [q * a for a in u]
            energy = Fraction(inputs["K"]) * (3 * q - inputs["r0"]) ** 2
            force = [(1 - q) * a for a in u]
            virial = [d[a] * force[b] for a, b in ((0, 0), (1, 1), (2, 2),
                                                   (0, 1), (0, 2), (1, 2))]
            satisfied = max(map(abs, force)) <= Fraction(inputs["threshold"])
            state = dict(case=case, image=i, tags=inputs["tags"], xyz=[0, 0, 0, *map(float, d)],
                         energy=float(energy), virial=list(map(float, virial)))
            print(json.dumps(dict(**provenance, **state, step=s, parameter=parameter,
                                  flag=relax and (endpoint or satisfied),
                                  force=[*map(float, (-v for v in force)), *map(float, force)])))
            if i == spec["selected"]:
                selected = state
    print(json.dumps(dict(**provenance, **selected, iterations=spec["evaluations"])))
