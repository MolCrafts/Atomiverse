"""Replay the terminal OH doublet and distinguish SCF scatter from observation error."""

import json
from pathlib import Path
from time import perf_counter

import molpy
import numpy as np

from atomiverse.scf import UHF


def check_components(actual, reference):
    assert np.isfinite(actual).all() and np.isfinite(reference).all()
    np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=0, equal_nan=False)


def main():
    pin = json.loads(Path(__file__).with_name("uhf-lowdin-chain.jsonl").read_text())
    expected = np.array([pin["lowdin_charge"], pin["lowdin_spin"]])
    assert np.isfinite(expected).all()
    # Opposite changes on the penultimate water preserve total spin.
    corrupted = expected.copy()
    corrupted[1, -5:-3] += [1e-12, -1e-12]
    np.testing.assert_allclose(corrupted.sum(axis=1), [0, 1], atol=1e-10, rtol=0)
    with np.testing.assert_raises(AssertionError):
        check_components(corrupted, expected)

    xyz = np.array(pin["positions_angstrom"])
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(float(np.ptp(xyz, axis=0).max()) + 24)
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("atomic_number", np.array(pin["atomic_numbers"], dtype=np.uint32))
    atoms.insert(
        "mass", np.array([15.999 if z == 8 else 1.008 for z in pin["atomic_numbers"]])
    )
    frame["atoms"] = atoms

    trials = []
    for trial in range(5):
        solver = UHF(
            pin["basis"].upper(),
            *pin["nelec"],
            tol=pin["energy_tol"],
            max_iter=pin["max_cycle"],
        )
        solver.init_guess = pin["guess"]
        solver.conv_tol_grad = pin["gradient_tol"]
        start = perf_counter()
        solver.run(frame)
        solved = perf_counter()
        assert solver.converged()
        pairs = []
        for _ in range(2):
            pairs.append([solver.lowdin_charge(frame), solver.lowdin_spin(frame)])
            if len(pairs) == 1:
                observed = perf_counter()
        end = perf_counter()
        values = np.asarray(pairs)
        trials.append(values)
        print(
            json.dumps(
                dict(
                    trial=trial,
                    energy_ha=solver.energy(),
                    iterations=solver.iterations(),
                    nelec=pin["nelec"],
                    scf_s=solved - start,
                    first_s=observed - solved,
                    repeat_s=end - observed,
                    totals=values.sum(axis=2).tolist(),
                    populations=values.tolist(),
                ),
                allow_nan=False,
            ),
            flush=True,
        )

    for first, repeated in trials:
        np.testing.assert_allclose(first, expected, rtol=0, atol=1e-6)
        for pair in (first, repeated):
            np.testing.assert_allclose(pair.sum(axis=1), [0, 1], atol=1e-10, rtol=0)
        check_components(repeated, first)
    for first, _ in trials[1:]:
        check_components(first, trials[0][0])


if __name__ == "__main__":
    main()
