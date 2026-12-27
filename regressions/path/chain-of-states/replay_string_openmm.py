"""Replay the closed-form strings and OpenMM samples through the public API."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np

if "--cuda" in sys.argv:
    from atomiverse.path import CudaStringMethod as StringMethod
else:
    from atomiverse.path import StringMethod

here = Path(__file__).resolve().parent
deck = json.loads(
    (here.parents[2] / "tools/openmm_oracle/inputs/string_method.json").read_text()
)
records = [
    json.loads(line) for line in (here / "string_openmm.jsonl").read_text().splitlines()
]


def endpoint(points):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, values in zip("xyz", np.array(points, dtype=float).T, strict=True):
        atoms.insert(key, values.copy())
    frame["atoms"] = atoms
    return frame


for case in deck["cases"]:
    name = case["name"]
    string = StringMethod(**case["controls"])
    if name == "muller_brown":
        string.use_muller_brown()
    else:
        string.use_double_well(case.get("coupling", 0))
    initial = case["initial"]
    updates = string.run(endpoint(initial[0]), endpoint(initial[-1]))
    errors = []

    def check(actual, expected):
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        errors.append(float(np.max(np.abs(np.subtract(actual, expected)))))

    if name == "muller_brown":
        if "--cuda" in sys.argv:
            import atomiverse.path

            cpu = atomiverse.path.StringMethod(**case["controls"])
            cpu.use_muller_brown()
            assert cpu.run(endpoint(initial[0]), endpoint(initial[-1])) == updates
            for i in range(1, string.n_images - 1):
                np.testing.assert_allclose(
                    string.projected_force(i), cpu.projected_force(i), atol=0, rtol=1e-9
                )
                for key in ("x", "y", "z", "fx", "fy", "fz"):
                    np.testing.assert_allclose(
                        string.image(i)["atoms"][key],
                        cpu.image(i)["atoms"][key],
                        atol=0,
                        rtol=1e-9,
                    )
        indices = [0, string.n_images - 1]
        assert 1 <= updates <= 80 and (string.converged or updates == 80)
        assert abs(string.max_energy() + 40.665) < 15
    else:
        indices = list(range(string.n_images))
        assert updates == 1 and string.converged == (name == "straight")
        for i in indices[1:-1]:
            if name == "chain":
                projected = [0, 0, 0, 0, -1, 0]
            elif name == "asymmetric":
                projected = [-0.6, -0.5, 0.25, 1.2, 0.75, -0.125]
            else:
                projected = [0, -initial[i][0][1], 0]
            observed = string.projected_force(i)
            check(observed, projected)
            for actual, expected in zip(observed, projected, strict=True):
                if expected == 0:
                    assert actual == 0
        if name == "straight":
            assert abs(string.energy(2) - 1) < 1e-9
            assert abs(string.max_energy() - string.energy(0) - 1) < 1e-9

    phase = "probes" if "probes" in case else "initial"
    samples = [r for r in records if r["case"] == name and r["phase"] == phase]
    for j, (i, sample) in enumerate(zip(indices, samples, strict=True)):
        assert sample["index"] == j and sample["positions"] == case[phase][j]
        frame = string.image(i)
        for prefix, field in (("", "positions"), ("f", "forces")):
            values = np.column_stack([frame["atoms"][prefix + k] for k in "xyz"])
            check(values, sample[field])
            if name == "straight":
                assert np.all(values[np.array(sample[field]) == 0] == 0)
        check(string.energy(i), sample["energy"])
        check(frame.meta["energy"], sample["energy"])
    print(
        json.dumps(
            dict(
                case=name,
                openmm=samples[0]["openmm"],
                updates=updates,
                converged=string.converged,
                max_error=max(errors),
            )
        )
    )
