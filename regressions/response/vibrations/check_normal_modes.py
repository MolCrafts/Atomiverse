"""Replay exact Cartesian curvatures and challenge the subspace checks."""

import json
import subprocess
import sys

import numpy as np

from check_fd_hessian import HERE, check_modes, curvature


def replay(case, pins, client):
    h, bound = curvature(case)
    data = [len(case["Z"])]
    for z, position in zip(case["Z"], case["xyz"], strict=True):
        data.extend([z, *position])
    data.extend(h.ravel())
    output = subprocess.check_output(
        [client], input=" ".join(map(str, data)), text=True
    )
    header, frequencies, vectors = output.splitlines()
    linear, imaginary, rows, cols = map(int, header.split())
    np.testing.assert_equal(linear, int(len(case["Z"]) == 2))
    np.testing.assert_equal(imaginary, int(case["k"] < 0))
    freq = np.array(frequencies.split(), float)
    modes = np.array(vectors.split(), float).reshape(rows, cols)

    def verify(values, columns):
        check_modes(case, pins, h, values, columns, h, bound, precomputed=True)

    verify(freq, modes)
    verify(freq, -modes)
    if case["id"] == "OH":
        with np.testing.assert_raises(AssertionError):
            verify(freq, modes / np.repeat(np.sqrt(case["mass"]), 3)[:, None])
    if case["id"] == "unstable":
        with np.testing.assert_raises(AssertionError):
            verify(-freq, modes)
    if case["id"] == "tetrahedron":
        rotated = modes.copy()
        rotated[:, :2] = modes[:, :2] @ np.array([[0.6, -0.8], [0.8, 0.6]])
        verify(freq, rotated)
        with np.testing.assert_raises(AssertionError):
            verify(freq, modes[:, [2, 1, 0, 3, 4, 5]])
    print(json.dumps(dict(id=case["id"], shape=modes.shape, frequency_cm=freq.tolist())))


if __name__ == "__main__":
    records = [
        json.loads(line)
        for line in (HERE / "fd_hessian_openmm.jsonl").read_text().splitlines()
    ]
    for fixture in json.loads((HERE / "fd_hessian.json").read_text()):
        replay(fixture, [p for p in records if p["id"] == fixture["id"]], sys.argv[1])
