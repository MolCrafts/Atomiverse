"""Replay analytic moving-tree pools through the public MC driver."""

import json
import math
import sys
from pathlib import Path

import atomiverse as av
import numpy as np
from replay import frame_for, sampler


def replay(deck, pin):
    case = pin["case"]
    deck = dict(deck, r0=pin["r0"])
    mover = av.CBMCMove if case == "terminal" else av.ExtendedCBMCMove
    args = ([deck["cases"][case]["path"]], 2, deck["bond_sigma"], deck["bias_beta"])
    measured = []
    for xyz, expected in zip(
        [deck["positions"], *pin["points"]],
        [pin["initial"], *pin["scores"]],
        strict=True,
    ):
        mc = sampler(deck, case, False, 1.0)
        mc.run(frame_for(deck, xyz), 0)
        measured.append(mc.current_energy())
        np.testing.assert_allclose(measured[-1], expected, atol=0, rtol=1e-8)

    # Negative control with the identical tape but frozen descendants.
    frozen = mover(*args)
    sampler(deck, case, False, 10.0, frozen).run(frame_for(deck, deck["positions"]), 1)
    assert (
        max(abs(np.subtract(frozen.last_proposal["forward"], pin["forward"]))) > 1e-10
    )
    for decision in pin["decisions"]:
        temperature = decision["temperature"]
        frame = frame_for(deck, deck["positions"])
        move = mover(*args, move_branches=True)
        mc = sampler(deck, case, False, temperature, move)
        assert mc.run(frame, 1) == mc.attempts() == 1
        p = move.last_proposal
        assert p["chosen"] == pin["chosen"]
        errors = []
        for key in ("forward", "reverse", "log_forward", "log_reverse", "log_ratio"):
            errors.append(float(np.max(np.abs(np.subtract(p[key], pin[key])))))
        # Reverse selection is essential even with the Gaussian term included.
        assert abs(p["log_ratio"] - pin["without_reverse"]) > 1e-10
        ratio = math.exp(sum(p["log_forward"]) - sum(p["log_reverse"]))
        errors.append(abs(ratio - pin["rosenbluth"]))
        selection = sum(
            math.log(p["reverse"][2 * i] / p["forward"][2 * i + j])
            for i, j in enumerate(p["chosen"])
        )
        errors.append(abs(p["log_ratio"] - selection - pin["gaussian_log_ratio"]))
        log_a = p["log_ratio"] - (measured[5] - measured[0]) / temperature
        probability = math.exp(min(log_a, 0))
        errors.append(abs(probability - decision["probability"]))
        assert all(e <= 1e-10 for e in errors), errors
        assert (
            mc.accepts()
            == int(decision["accepted"])
            == int(deck["uniform"][-1] < probability)
        )
        xyz = np.array([frame["atoms"][key] for key in "xyz"]).T
        np.testing.assert_allclose(
            xyz, decision["final"], atol=1e-13 if mc.accepts() else 0, rtol=0
        )
        np.testing.assert_array_equal(frame["atoms"]["tag"], deck["tags"])
        np.testing.assert_array_equal(
            np.array([frame["bonds"][k] for k in ("atomi", "atomj")]).T, deck["bonds"]
        )
        np.testing.assert_allclose(
            mc.current_energy(), measured[5 if mc.accepts() else 0], rtol=1e-8, atol=0
        )
        print(
            json.dumps(
                dict(
                    case=case,
                    r0=deck["r0"],
                    temperature=temperature,
                    accepted=mc.accepts(),
                    probability=probability,
                    max_error=max(errors),
                    coordinate_error=float(abs(xyz - decision["final"]).max()),
                )
            )
        )


if __name__ == "__main__":
    deck = json.loads(Path("tools/openmm_oracle/inputs/cbmc.json").read_text())
    pins = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    for case in deck["cases"]:
        assert {
            d["accepted"] for p in pins if p["case"] == case for d in p["decisions"]
        } == {True, False}
    for record in pins:
        replay(deck, record)
