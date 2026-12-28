"""Run with a PATH-enabled Atomiverse installation."""

import json
from pathlib import Path

import molpy
import numpy as np

from atomiverse.path import EigenvectorFollowing


def check(actual, expected):
    expected = np.asarray(expected)
    error = np.abs(np.asarray(actual) - expected)
    bound = np.where(expected == 0, 1e-12, 1e-9 * np.abs(expected))
    assert np.all(error <= bound), (actual, expected)
    return float(error.max())


def frame_at(q):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    xyz = np.array(q, dtype=float).reshape(-1, 3)
    for key, col in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, col.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    frame["atoms"] = atoms
    return frame


def read(frame, prefix=""):
    return np.column_stack([frame["atoms"][prefix + k] for k in "xyz"]).ravel()


u = np.array([1, 0, 0, 2, 0, 0]) / np.sqrt(5)


def physical(frame, name):
    q = read(frame)
    if name == "coupled":
        energy = q @ q - 2 * (u @ q) ** 2
        force = -2 * q + 4 * (u @ q) * u
    elif name == "quartic":
        x, y, z = q
        energy = (x * x - 1) ** 2 + y * y + 1.5 * z * z
        force = np.array([4 * x * (1 - x * x), -2 * y, -3 * z])
    else:
        signs = {"positive": [1, 1, 1], "two": [-1, -1, 1], "signed": [1, -1, 1]}[name]
        energy = q @ (signs * q)
        force = -2 * q * signs
    frame.meta["energy"] = float(energy)
    for k, col in zip("xyz", force.reshape(-1, 3).T, strict=True):
        frame["atoms"]["f" + k] = col.copy()


def search(name, start, spectrum, mode=None, fixed=False, **kwargs):
    frame = frame_at(start)
    if fixed:
        mask = molpy.Block()
        for key, value in zip(
            ("tag", "fixed_x", "fixed_y", "fixed_z"), (1, 0, 1, 0), strict=True
        ):
            mask.insert(key, np.array([value], dtype=np.int32))
        frame["fixed_axes"] = mask

    def callback(image):
        if fixed:
            assert read(image)[1] == start[1]
        physical(image, name)

    method = EigenvectorFollowing(gradient_tol=1e-13, **kwargs)
    method.set_force_fn(callback)
    steps = method.run(frame, 80)
    assert steps == method.iterations
    assert method.converged == (mode is not None), (name, read(frame), method.spectrum)
    q = np.zeros(len(start)) if method.converged else np.array(start)
    if fixed:
        q[1] = start[1]
    ref = frame_at(q)
    physical(ref, name)
    error = max(
        check(read(frame), q),
        check(method.spectrum, spectrum),
        check(read(frame, "f"), read(ref, "f")),
        check(frame.meta["energy"], ref.meta["energy"]),
    )
    if mode is not None:
        error = max(
            error,
            check(np.sign(np.dot(mode, method.mode)) * np.array(method.mode), mode),
            check(method.curvature, spectrum[0]),
            check(method.gradient_norm, 0),
        )
    print(
        json.dumps(
            dict(
                case=name,
                start=start,
                steps=steps,
                rejections=method.rejections,
                spectrum=method.spectrum,
                max_error=error,
                converged=method.converged,
            )
        )
    )
    return method


for line in Path(__file__).with_name("openmm.jsonl").read_text().splitlines():
    record = json.loads(line)
    sample = frame_at(record["position_A"])
    physical(sample, record["case"])
    check(sample.meta["energy"], record["energy_eV"])
    check(read(sample, "f"), record["force_eV_A"])

search("signed", [0.15, 0.2, 0], [-2, 2, 2], [0, 1, 0])
search("coupled", [0.2, 0.1, -0.1, 0.35, 0.05, 0.1], [-2, 2, 2, 2, 2, 2], u)
search("quartic", [0.8, 0.2, -0.1], [-4, 2, 3], [1, 0, 0], initial_mode=2)
retry = search("quartic", [0.55, 0, 0], [-4, 2, 3], [1, 0, 0], radius=1, max_radius=1)
assert retry.rejections > 0
del retry
search("quartic", [0.25, 0.2, 0.1], [-4, 3], [1, 0], fixed=True)
for minimum in [-1, 1]:
    search("quartic", [minimum, 0, 0], [2, 3, 8])
search("positive", [0, 0, 0], [2, 2, 2])
search("two", [0, 0, 0], [-2, -2, 2])
