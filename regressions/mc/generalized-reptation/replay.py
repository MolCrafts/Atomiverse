"""Replay fixed graphs and rescore public MC transfers with OpenMM."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DECK = json.loads(
    (ROOT / "tools/openmm_oracle/inputs/generalized_reptation.json").read_text()
)


def frame_for(deck, graph):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(float(deck["box"]))
    atoms = molpy.Block()
    for key, values in zip("xyz", np.asarray(graph["xyz"], dtype=float).T):
        atoms.insert(key, values.copy())
    atoms.insert("mass", np.ones(len(deck["tags"])))
    atoms.insert("tag", np.asarray(deck["tags"], dtype=np.int32))
    frame["atoms"] = atoms
    for name, keys in (("bonds", "ij"), ("angles", "ijk")):
        if not len(graph[name]):
            continue
        block = molpy.Block()
        for key, values in zip(keys, np.asarray(graph[name], dtype=np.uint32).T):
            block.insert("atom" + key, values.copy())
        block.insert("type_id", np.zeros(len(graph[name]), dtype=np.uint32))
        frame[name] = block
    return frame


def sampler(deck, seed, angular=True):
    mc = av.MC(1.0, seed)
    mc.set_mover(av.GeneralizedReptationMove(deck["sigma"]))
    mc.set_evaluator(av.BondHarmonic([deck["kb"]], [deck["r0"]]))
    if angular:
        mc.set_evaluator(av.AngleHarmonic([deck["ka"]], [deck["theta0"]]))
    return mc


if __name__ == "__main__":
    for line in Path(__file__).with_name("openmm.jsonl").read_text().splitlines():
        pin = json.loads(line)
        values = []
        for name in ("before", "after"):
            graph = DECK[name]
            if not pin["angular"]:
                graph = dict(graph, angles=[])
            scores = []
            for kb, ka in ((DECK["kb"], 0), (0, DECK["ka"]), (DECK["kb"], DECK["ka"])):
                driver = sampler(dict(DECK, kb=kb, ka=ka), 191, pin["angular"])
                driver.run(frame_for(DECK, graph), 0)
                scores.append(driver.current_energy())
            values.append(np.array(scores))
        if pin["reverse"]:
            values.reverse()
        for key, result in zip(
            ("before", "after", "delta"), [*values, values[1] - values[0]]
        ):
            np.testing.assert_allclose(result, pin[key], rtol=1e-9, atol=0)
        print(
            json.dumps(
                dict(version=pin["version"], delta=(values[1] - values[0]).tolist())
            )
        )
