"""Check public Python NPA records against PySCF and optionally CPU FP64."""

import json
import sys
from pathlib import Path

import numpy as np


cases = json.loads(Path("tools/pyscf_oracle/inputs/npa.json").read_text())


def records(path):
    rows = [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.startswith('{"')
    ]
    assert len(rows) == len(cases)
    return {r["case"]: r for r in rows}


pins = records(sys.argv[1])
cpu = records(sys.argv[2])
fields = ("alpha", "beta", "population", "charge", "spin")
for path in sys.argv[2:]:
    results = cpu if path == sys.argv[2] else records(path)
    for case in cases:
        name = case["id"]
        r, pin = results[name], pins[name]
        assert r["converged"] and pin["converged"] and pin["restored"]
        assert r["atoms"] == pin["atoms"]
        assert np.isfinite(pin["energy_Ha"]) and np.isfinite(r["energy_Ha"]), name
        if results is not cpu:
            np.testing.assert_allclose(
                r["energy_Ha"],
                cpu[name]["energy_Ha"],
                atol=0,
                rtol=1e-9,
                err_msg=f"{name} energy_Ha",
            )
        electrons = sum({"O": 8, "H": 1}[a] for a in r["atoms"]) - case["charge"]
        np.testing.assert_allclose(
            [sum(r[k]) for k in fields[2:]],
            [electrons, case["charge"], case["spin"]],
            atol=1e-10,
            rtol=0,
        )
        for key in fields:
            values = np.asarray(r[key])
            assert values.shape == (len(r["atoms"]),) and np.isfinite(values).all()
            np.testing.assert_allclose(
                values, pin[key], atol=1e-6, rtol=0, err_msg=f"{name} {key}"
            )
            if name == "permuted":
                np.testing.assert_allclose(
                    values, np.roll(results["asymmetric"][key], 1), atol=1e-10, rtol=0
                )
            if results is not cpu:
                zero = key == "spin" and not case["spin"]
                np.testing.assert_allclose(
                    values,
                    cpu[name][key],
                    atol=1e-12 if zero else 0,
                    rtol=1e-9,
                    err_msg=f"{name} {key}",
                )
    print(path, "passed against PySCF", pins["water"]["pyscf"])
