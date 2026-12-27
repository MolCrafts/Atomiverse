"""Replay independent energy and gradient pins through Minimize."""

import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qmmm"))
from compare_mechanical import check, evaluate  # noqa: E402

deck = json.loads(
    (HERE.parents[2] / "tools/openmm_oracle/inputs/qmmm_opt.json").read_text()
)
start = next(s for s in deck["snapshots"] if s["case"] == "start")
params = deck | start
initial = start | dict(qm_count=2)


def optimize(budget):
    result = {}
    raw = evaluate(initial, True, True, params, budget=budget, result=result)
    xyz = result["xyz_A"]
    np.testing.assert_array_equal(xyz[3:], start["xyz_A"][3:])
    return raw, result["status"], xyz


if __name__ == "__main__":
    raw, status, xyz = optimize(100)
    print(status.iterations, status.stop_reason, xyz.tolist(), raw[3])
    assert status.converged and status.stop_reason == "force_converged"
    assert np.linalg.norm(xyz - start["xyz_A"]) > 0
    rows = (HERE / "observations.jsonl").read_text().splitlines()
    for snapshot, line in zip(deck["snapshots"], rows, strict=True):
        row = json.loads(line)
        assert row["case"] == snapshot["case"]
        final = row["case"] == "final"
        if final or "budget" in snapshot:
            actual = xyz if final else optimize(snapshot["budget"])[2]
            np.testing.assert_allclose(actual, row["xyz_A"], atol=1e-10, rtol=0)
        check(
            row,
            params if final or "budget" in snapshot else deck | snapshot,
            1,
            raw if final else None,
        )
