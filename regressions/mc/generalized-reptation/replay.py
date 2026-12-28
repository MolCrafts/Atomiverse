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

    import subprocess
    import sys

    from pin_generalized_reptation import energies

    def squared(graph):
        i, j = np.asarray(graph["bonds"]).T
        xyz = np.asarray(graph["xyz"])
        v = xyz[i] - xyz[j]
        v -= DECK["box"] * np.rint(v / DECK["box"])
        return np.sum(v * v)

    def correction(old, new):
        return (squared(new) - squared(old)) / (2 * DECK["sigma"] ** 2)

    before, after = DECK["before"], DECK["after"]
    # Prescribed MIC vectors (-0.9,0,0) and (0.2,1.2,0.4).
    np.testing.assert_allclose(
        [correction(before, after), correction(after, before)],
        [0.415, -0.415],
        rtol=0,
        atol=1e-12,
    )
    old = before
    energy = energies(DECK, old, "Reference")[2]
    driver = sampler(DECK, 191)
    driver.run(frame_for(DECK, old), 0)
    current = driver.current_energy()
    counts = [0, 0]
    errors = []
    output = subprocess.check_output([sys.argv[1]], text=True)
    for line in output.splitlines():
        if not line.startswith("trial "):
            continue
        values = np.fromstring(line[6:], sep=" ")
        accepted, ratio, trial = values[:3]
        graph = dict(
            xyz=values[3:18].reshape(5, 3),
            bonds=values[18:24].astype(int).reshape(3, 2),
            angles=values[24:].astype(int).reshape(1, 3),
        )
        if "omit-angle" in sys.argv:
            graph["angles"] = old["angles"]
        expected = energies(DECK, graph, "Reference")[2]
        np.testing.assert_allclose(
            trial - current, expected - energy, rtol=1e-9, atol=0
        )
        if "invert" in sys.argv:
            ratio = -ratio
        np.testing.assert_allclose(ratio, correction(old, graph), rtol=0, atol=1e-12)
        errors.append(
            [
                abs(((trial - current) - (expected - energy)) / (expected - energy)),
                abs(ratio - correction(old, graph)),
            ]
        )
        counts[int(accepted)] += 1
        if accepted:
            old, energy, current = graph, expected, trial
    assert min(counts) > 0
    print(
        json.dumps(
            dict(
                version=pin["version"],
                rejected=counts[0],
                accepted=counts[1],
                max_errors=np.max(errors, axis=0).tolist(),
            )
        )
    )
