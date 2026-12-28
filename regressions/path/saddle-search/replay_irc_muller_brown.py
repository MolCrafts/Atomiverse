"""Replay the Fukui branches and reject exchanged directions."""

import json
import math
from pathlib import Path

import molpy
import numpy as np

from atomiverse.path import Irc
from pin_irc_muller_brown import surface

pin = json.loads(Path(__file__).with_name("irc_muller_brown.jsonl").read_text())
controls = pin["controls"]
tol = pin["tolerances"]
saddle = molpy.Frame()
saddle.meta["units_style"] = "metal"
atoms = molpy.Block()
for key, value in zip(("x", "y", "z", "mass"), [*pin["saddle"], pin["mass"]]):
    atoms.insert(key, np.array([value], dtype=float))
saddle["atoms"] = atoms


def replay(sign=1, mode=pin["mode"], **changes):
    settings = controls | changes
    irc = Irc(**settings)
    irc.use_muller_brown()
    irc.run(saddle, *(sign * v for v in mode))
    histories = []
    max_error = 0.0
    for branch in ("forward", "backward"):
        energies = getattr(irc, branch + "_energies")
        updates = getattr(irc, branch + "_updates")
        converged = getattr(irc, branch + "_converged")
        assert updates == len(energies) - 1 <= settings["max_steps"]
        assert getattr(irc, branch + "_final_energy") == energies[-1]
        history = []
        for i, energy in enumerate(energies):
            image = getattr(irc, branch + "_image")(i)
            assert image.meta["energy"] == energy
            p = tuple(float(image["atoms"][k][0]) for k in "xyz")
            f = tuple(float(image["atoms"]["f" + k][0]) for k in "xyz")
            assert all(map(math.isfinite, (*p, *f, energy)))
            expected, force = surface(pin["coefficients"], *p)
            de = abs(energy - expected)
            df = max(abs(a - b) for a, b in zip(f, force))
            assert de <= tol["energy"] and df <= tol["force"]
            max_error = max(max_error, de, df)
            if history:
                prev, prev_f, _ = history[-1]
                distance = math.dist(p, prev)
                assert 0 < distance <= settings["step"] + tol["endpoint"]
                assert energy <= history[-1][2] + tol["energy"]
                target = [
                    x + distance * v / math.hypot(*prev_f) for x, v in zip(prev, prev_f)
                ]
                assert math.dist(p, target) <= tol["endpoint"]
            stopped = math.hypot(*f) < settings["f_tol"]
            assert stopped == (i == updates and converged)
            history.append((p, f, energy))
        assert (
            abs(getattr(irc, branch + "_final_force_norm") - math.hypot(*f))
            <= tol["force"]
        )
        assert converged or updates == settings["max_steps"]
        histories.append(history)
    print(
        json.dumps(
            dict(
                python=pin["python"],
                sign=sign,
                settings=settings,
                max_error=max_error,
                updates=[len(h) - 1 for h in histories],
                endpoints=[h[-1] for h in histories],
            )
        )
    )
    return histories


def check_direction(histories):
    assert all(h[-1][2] < -50 for h in histories)
    for h, branch, basin in zip(histories, ("forward", "backward"), pin["basins"]):
        kick = pin["landmarks"][branch]["position"]
        assert math.dist(h[0][0], kick) <= tol["endpoint"], "wrong kick direction"
        distances = {name: math.dist(h[-1][0], p) for name, p in pin["minima"].items()}
        assert min(distances, key=distances.get) == basin
        assert distances[basin] <= 2 * controls["step"] + math.sqrt(2) * 0.0005


normal = replay()
check_direction(normal)
reverse = replay(-1)
assert reverse == normal[::-1]
try:
    check_direction(reverse)
except AssertionError as error:
    if str(error) != "wrong kick direction":
        raise
    print(json.dumps({"negative_control": str(error)}))
else:
    raise AssertionError("reversed mode passed the original direction check")

for h in replay(max_steps=200, f_tol=0.01, kick=0.1):
    assert h[-1][2] < -50
    assert all(b[2] <= a[2] + 1 for a, b in zip(h, h[1:]))
assert all(len(h) == 1 for h in replay(f_tol=1e3))
assert all(len(h) == 2 for h in replay(max_steps=1))

ref = pin["refined"]
for key, value in zip("xy", ref["saddle"]):
    saddle["atoms"][key] = np.array([value])
paths = replay(mode=ref["mode"], kick=ref["kick"], max_steps=2000, f_tol=1e-8)


def check_roots(pair):
    for h, well in zip(pair, ref["wells"], strict=True):
        p, f, energy = h[-1]
        assert math.hypot(*f) < 1e-8
        assert math.dist(p[:2], well["position"]) <= tol["endpoint"], "wrong basin"
        assert energy < -50 and abs(energy - well["energy"]) <= tol["energy"]


check_roots(paths)
try:
    check_roots([paths[0], paths[0]])
except AssertionError as error:
    if str(error) != "wrong basin":
        raise
    print(json.dumps({"negative_control": str(error)}))
else:
    raise AssertionError("duplicate kick passed")
