"""Replay the tagged OpenMM RMSD deck through Python Evaluate and MD."""

import json
from pathlib import Path

import molpy
import numpy as np

import atomiverse as av


def frame_from_rows(rows):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(40.0)
    atoms = molpy.Block()
    atoms.insert("mass", np.full(len(rows), 12.0))
    atoms.insert("atomic_number", np.full(len(rows), 6, dtype=np.uint64))
    atoms.insert("type_id", np.zeros(len(rows), dtype=np.uint64))
    tags, *xyz = zip(*rows)
    atoms.insert("tag", np.array(tags, dtype=np.int32))
    for axis, values in zip("xyz", xyz, strict=True):
        atoms.insert(axis, np.array(values, dtype=float))
    frame["atoms"] = atoms
    return frame


def replay(case, pin, md):
    expected = np.r_[
        pin["rmsd"],
        pin["energy"],
        pin["energy"],
        np.ravel(pin["forces"]),
        pin["virial"],
    ]
    for stride in (1, -1):
        cv = av.RmsdCV(frame_from_rows(case["reference"][::stride]))
        window = av.HarmonicBias(cv, case["k"], case["center"])
        frame = frame_from_rows(case["current"][::stride])
        if md:
            driver = av.MD(units="metal")
            driver.set_integrator(av.VelocityVerlet(0.001))
            driver.set_evaluator(window).run(frame, 0)
        else:
            av.Evaluate(units="metal").set_evaluator(window).run(frame)
        atoms = frame["atoms"]
        tags = list(atoms["tag"])
        assert sorted(tags) == pin["tags"] == sorted(row[0] for row in case["current"])
        forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[
            [tags.index(tag) for tag in pin["tags"]]
        ]
        actual = np.r_[
            window.last_cv(),
            window.last_bias_energy(),
            frame.meta["energy"],
            forces.ravel(),
            frame.meta["stress"],
        ]
        error = np.abs(actual - expected)
        np.testing.assert_array_less(
            error,
            np.where(expected == 0, 1e-12, 1e-8 * np.abs(expected)),
            err_msg=f"{case['case']} md={md} stride={stride}",
        )
        nonzero = expected != 0
        print(
            json.dumps(
                dict(
                    case=case["case"],
                    openmm=pin["version"],
                    md=md,
                    stride=stride,
                    values=actual.tolist(),
                    max_relative=(error[nonzero] / abs(expected[nonzero])).max(
                        initial=0
                    ),
                    max_zero=error[~nonzero].max(initial=0),
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    deck = here.parents[2] / "tools/openmm_oracle/inputs/rmsd.json"
    cases = json.loads(deck.read_text())
    records = (here / "openmm.jsonl").read_text().splitlines()
    assert len({case["case"] for case in cases}) == len(cases)
    for case, record in zip(cases, records, strict=True):
        pin = json.loads(record)
        assert case["case"] == pin["case"]
        for use_md in (False, True):
            replay(case, pin, use_md)
