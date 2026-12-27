"""Compare public MD positions and velocities by tag against LAMMPS."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import MD, FixEfield, FixWallReflect

KEYS = ("x", "y", "z", "vx", "vy", "vz")
CASES = list(
    map(json.loads, Path(__file__).with_name("pins.jsonl").read_text().splitlines())
)


def replay(case, omit=False):
    states = case["states"] or CASES[0]["states"][:1]
    initial = states[0]["atoms"]
    tags = np.array([3, 6, 2, 1, 5, 4], dtype=np.int32)
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    atoms.insert("tag", tags)
    atoms.insert("type_id", np.ones(len(tags), dtype=np.uint32))
    atoms.insert("charge", np.zeros(len(tags)))
    atoms.insert("mass", np.ones(len(tags)))
    for j, key in enumerate(KEYS):
        atoms.insert(key, np.array([initial[str(i)][j] for i in tags]))
    frame["atoms"] = atoms
    sim = MD(dt=0.25, units="lj")
    sim.set_evaluator(FixEfield(0, 0, 0))
    if not omit:
        for face, c in case["faces"].items():
            sim.set_observer(
                FixWallReflect(
                    "xyz".index(face[0]), -1 if face.endswith("lo") else 1, c
                )
            )
    if "error" in case:
        frame.box = molpy.Box.cube(64)
        try:
            sim.run(frame, 0)
        except ValueError as exc:
            assert "periodic" in str(exc)
            return
        raise AssertionError("periodic wall accepted")
    previous = 0
    for state in states:
        sim.run(frame, state["step"] - previous)
        previous = state["step"]
        out = frame["atoms"]
        values = np.column_stack([out[key] for key in KEYS])
        by_tag = dict(zip(map(str, out["tag"]), values, strict=True))
        assert by_tag.keys() == initial.keys()
        failures = set()
        for tag, target in state["atoms"].items():
            for key, x, y, start in zip(
                KEYS, by_tag[tag], target, initial[tag], strict=True
            ):
                tol = 0 if y == start else 1e-8 * abs(y)
                if not abs(x - y) <= tol:
                    failures.add((tag, key))
        if omit and previous == 1:
            assert failures == {("1", "x"), ("1", "vx")}, failures
            return
        assert not failures, (case["case"], previous, failures)
    assert not omit
    return np.stack([by_tag[tag] for tag in sorted(by_tag)])


if __name__ == "__main__":
    final = {case["case"]: replay(case) for case in CASES}
    np.testing.assert_array_equal(final["split"], final["whole"])
    replay(next(c for c in CASES if c["case"] == "xlo"), omit=True)
    print(
        json.dumps(
            dict(
                lammps=CASES[0]["version"],
                cases=list(final),
                omitted_wall_mismatches=["1:x", "1:vx"],
            )
        )
    )
