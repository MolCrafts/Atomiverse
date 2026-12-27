"""Check public NVT translation decisions and resolved frames against OpenMM and LAMMPS."""

import argparse
import json
from math import exp, isclose
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

TAGS = [7, 31]
# Row 1 in every trial. See REFERENCE.md for the independent libstdc++ replay.
DRAWS = [
    (
        "cross",
        [-0.2887124838388877, -0.82567380667071144, 0.75572460829362331],
        0.10500632922196933,
    ),
    (
        "reject",
        [1.5734644948168079, -1.5128781214704703, 1.8184051137911399],
        0.94556359603924955,
    ),
    (
        "continue",
        [0.86100818963466441, -0.35706026801155932, 1.3559743407626348],
        0.6523364689754414,
    ),
]


def dimer(x=0.25):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    atoms.insert("tag", np.array(TAGS, dtype=np.int32))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
    atoms.insert("mass", np.ones(2))
    for axis, a, b in zip("xyz", (1.25, 4.0, 4.0), (x, 4.5, 4.25)):
        atoms.insert(axis, np.array([a, b]))
        atoms.insert("i" + axis, np.zeros(2, dtype=np.int32))
    frame["atoms"] = atoms
    return frame


def configure(driver):
    driver.set_neighbor(av.NeighborList(3, 0.3))
    driver.set_evaluator(av.PairLJCut(1, 1, 3, energy_shift=True))


def chain(seed=290417, delta=2):
    mc = av.MC(0.5, seed, units="lj")
    configure(mc)
    mc.set_mover(av.TranslateMove(delta))
    return mc


def snapshot(frame):
    return {
        key: np.asarray(frame["atoms"][key]).copy()
        for key in ("tag", "x", "y", "z", "ix", "iy", "iz")
    }


def check_state(mc, frame, expected, attempts, accepts, pin):
    for key, column in expected.items():
        np.testing.assert_array_equal(
            frame["atoms"][key], column, err_msg=f"trial {attempts} {key}"
        )
    for verb in [(), ("displace",)]:
        assert (mc.attempts(*verb), mc.accepts(*verb)) == (attempts, accepts)

    copy = dimer()
    for key, column in expected.items():
        copy["atoms"].insert(key, column)
    evaluate = av.Evaluate(units="lj")
    configure(evaluate)
    evaluate.run(copy)
    atoms = copy["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], TAGS)
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order]
    values = [copy.meta["energy"], *forces.flat, *copy.meta["stress"]]
    actual = [mc.current_energy(), frame.meta["energy"], *values]
    for value, ref in zip(actual, [pin[0], pin[0], *pin], strict=True):
        assert isclose(value, ref, rel_tol=1e-8, abs_tol=0 if ref else 1e-12), (
            value,
            ref,
        )
    print(json.dumps(dict(attempts=attempts, accepts=accepts, values=values)))


def replay():
    pins = {}
    for line in Path(__file__).with_name("REFERENCE.md").read_text().splitlines():
        if line.startswith('{"LAMMPS"'):
            record = json.loads(line)
            assert record["LAMMPS"] == 20250722
            pins[record["state"]] = record["values"]

    scores = {}
    for line in Path(__file__).with_name("openmm.jsonl").read_text().splitlines():
        record = json.loads(line)
        name = record["case"]
        assert record["platform"] == "Reference"
        scores[name] = record["energy"]
        values = [scores[name], *np.asarray(record["forces"]).flat]
        for value, ref in zip(values, pins[name][:7], strict=True):
            assert isclose(value, ref, rel_tol=1e-8, abs_tol=0 if ref else 1e-12)
    assert scores.keys() == pins.keys()

    frame, mc = dimer(), chain()
    expected = snapshot(frame)
    mc.run(frame, 0)
    assert mc.last_trial_energy() is None
    check_state(mc, frame, expected, 0, 0, pins["A"])
    start, accepts = "A", 0
    for trial, (name, delta, uniform) in enumerate(DRAWS, 1):
        probability = min(1, exp((scores[start] - scores[name]) / 0.5))
        commit = uniform < probability
        assert commit == (name != "reject")
        candidate = snapshot(frame)
        for axis, shift in zip("xyz", delta):
            image, position = divmod(expected[axis][1] + shift, 12)
            candidate[axis][1] = position
            candidate["i" + axis][1] += int(image)
        d = np.array([candidate[k][0] - candidate[k][1] for k in "xyz"])
        d -= 12 * np.rint(d / 12)
        q = d @ d
        if commit:
            assert q < 9
            expected = candidate
            start = name
            accepts += 1
        else:
            assert q > 3.3**2 and candidate["ix"][1] == 0
            assert np.linalg.norm(delta) > 0.15
        mc.run(frame, 1)
        assert isclose(
            mc.last_trial_energy(),
            scores[name],
            rel_tol=1e-8,
            abs_tol=0 if scores[name] else 1e-12,
        )
        check_state(mc, frame, expected, trial, accepts, pins[start])

    other = dimer(5.0)
    mc.run(other, 0)
    check_state(mc, other, snapshot(frame), 3, 2, pins["continue"])
    outside, fresh = dimer(5.0), chain()
    expected = snapshot(outside)
    fresh.run(outside, 0)
    check_state(fresh, outside, expected, 0, 0, pins["outside"])

    # One run keeps the neighbor list live across rejection and continuation.
    frame, mc = dimer(), chain(1792066)
    expected = snapshot(frame)
    depart = np.array([-1.68267675392567, -0.44908871927331084, 1.974481554836625])
    reuse = [-0.092585791654192784, -0.075138170434235541, 0.0067121046967320019]
    assert np.linalg.norm(depart + [-1, 0.5, 0.25]) > 3.3
    assert np.linalg.norm(reuse) < 0.15
    assert 0.61359200499733291 > exp((pins["A"][0] - pins["depart"][0]) / 0.5)
    assert 0.011088721581948482 < exp((pins["A"][0] - pins["reuse"][0]) / 0.5)
    for axis, shift in zip("xyz", reuse):
        expected[axis][1] += shift
    probe, separate = dimer(), chain(1792066)
    separate.run(probe, 1)
    assert abs(separate.last_trial_energy() - scores["depart"]) <= 1e-12
    check_state(separate, probe, snapshot(frame), 1, 0, pins["A"])
    mc.run(frame, 2)
    assert isclose(mc.last_trial_energy(), scores["reuse"], rel_tol=1e-8)
    check_state(mc, frame, expected, 2, 1, pins["reuse"])

    whole, split = chain(17, 0.35), chain(17, 0.35)
    a, b = dimer(), dimer()
    whole.run(a, 64)
    split.run(b, 23)
    split.run(b, 41)
    for key, column in snapshot(a).items():
        np.testing.assert_array_equal(b["atoms"][key], column)
    assert whole.last_trial_energy() == split.last_trial_energy()
    assert whole.attempts() == split.attempts() == 64
    assert 0 < whole.accepts() == split.accepts() < 64
    assert (
        whole.current_energy()
        == split.current_energy()
        == a.meta["energy"]
        == b.meta["energy"]
    )


def cuda_replay():
    from atomiverse.montecarlo import CudaMC

    cpu, gpu = chain(), CudaMC(0.5, 290417, units="lj")
    configure(gpu)
    gpu.set_mover(av.TranslateMove(2))
    a, b = dimer(), dimer()
    for name, delta, uniform in DRAWS:
        cpu.run(a, 1)
        gpu.run(b, 1, replay=[(1, *delta, uniform)])
        assert cpu.attempts() == gpu.attempts()
        assert cpu.accepts() == gpu.accepts()
        for key, values in snapshot(a).items():
            np.testing.assert_allclose(b["atoms"][key], values, rtol=1e-9, atol=0)
        for read in ("current_energy", "last_trial_energy"):
            expected, actual = getattr(cpu, read)(), getattr(gpu, read)()
            assert isclose(expected, actual, rel_tol=1e-9), (name, expected, actual)
        print(
            json.dumps(
                dict(
                    case=name,
                    candidate=gpu.last_trial_energy(),
                    energy=gpu.current_energy(),
                )
            )
        )

    # In a single call the rejected crossing is an intermediate trial.
    batch = CudaMC(0.5, 290417, units="lj")
    configure(batch)
    batch.set_mover(av.TranslateMove(2))
    resolved = dimer()
    draws = [(1, *delta, uniform) for _, delta, uniform in DRAWS]
    batch.run(resolved, len(draws), replay=draws)
    assert batch.accepts() == gpu.accepts()
    assert batch.attempts() == gpu.attempts()
    for key, values in snapshot(b).items():
        np.testing.assert_array_equal(resolved["atoms"][key], values)
    for read in ("current_energy", "last_trial_energy"):
        assert isclose(getattr(batch, read)(), getattr(gpu, read)(), rel_tol=1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="also check CUDA against CPU")
    args = parser.parse_args()
    replay()
    if args.cuda:
        cuda_replay()
