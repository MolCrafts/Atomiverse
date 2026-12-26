"""Replay the archived LJ trajectory through public Python MD."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

pins = [
    json.loads(line)
    for line in Path(__file__).with_name("REFERENCE.md").read_text().splitlines()
    if line.startswith("{")
]
assert [pin["step"] for pin in pins] == list(range(21))


def replay(integrator, chunks):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(15.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array(pins[0]["ids"], dtype=np.int32))
    atoms.insert("type_id", np.array([1, 2, 1, 2], dtype=np.uint32))
    atoms.insert("mass", np.array([1.0, 2.0, 1.0, 2.0]))
    for field, prefix in (("x", ""), ("v", "v")):
        for axis, column in zip("xyz", np.array(pins[0][field]).reshape(-1, 3).T):
            atoms.insert(prefix + axis, column.copy())
    frame["atoms"] = atoms
    sim = av.MD(device="cpu", units="lj")
    sim.set_integrator(integrator)
    sim.set_neighbor(av.NeighborList(2.5, 0.3))
    sim.set_evaluator(av.PairLJCut(1.0, 1.0, 2.5))
    step = 0
    for count in chunks:
        sim.run(frame, count)
        step += count
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(atoms["tag"][order], pins[step]["ids"])
        for field, prefix in (("x", ""), ("v", "v")):
            values = np.column_stack([atoms[prefix + axis] for axis in "xyz"])
            np.testing.assert_allclose(
                values[order].ravel(),
                pins[step][field],
                rtol=1e-8,
                atol=0,
                equal_nan=False,
                err_msg=f"step {step} {field}",
            )


if __name__ == "__main__":
    for chunks in ([0] + [1] * 20, [7, 13], [20]):
        replay(av.NVELimit(dt=0.01, xmax=0.002), chunks)
        print("Matched LAMMPS 20250722", chunks)
    try:
        replay(av.VelocityVerlet(0.01), [1])
    except AssertionError as error:
        if "step 1 x" not in str(error):
            raise
        print("Ordinary Verlet differed at step 1 as expected")
    else:
        raise AssertionError("Ordinary Verlet unexpectedly matched the capped drift")
