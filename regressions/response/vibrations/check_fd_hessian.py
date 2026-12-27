"""Compare a standalone fd_hessian client with pinned samples and closed forms."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
# CODATA 2014 eV/Å²/amu to squared cm⁻¹ (the Hartree and Bohr cancel).
CM = np.sqrt(1.6021766208e-19 * 1e20 * 6.022140857e26) / (2 * np.pi * 29979245800)


def spring_pins():
    """Group the OpenMM samples and PySCF mode pins by spring fixture."""
    pins = {}
    for line in (HERE / "fd_hessian_openmm.jsonl").read_text().splitlines():
        record = json.loads(line)
        pins.setdefault(record["id"], []).append(record)
    return pins


def wavenumber(value):
    """Convert mass-weighted curvature to signed cm⁻¹."""
    return np.sign(value) * np.sqrt(abs(value)) * CM


def spectrum(xyz, mass, k):
    """Analytic eigenvalues and orthonormal bases for the fixture symmetries."""
    if len(mass) == 2:
        direction = xyz[1] - xyz[0]
        stretch = np.outer([1, -1] / np.sqrt(mass), direction).reshape(-1, 1)
        yield k * sum(1 / mass), stretch / np.linalg.norm(stretch)
    elif len(mass) == 4:
        diagonal = [np.diag([1, -1, 0]), np.diag([1, 1, -2])]
        shear = []
        for i, j in [(0, 1), (1, 2), (0, 2)]:
            strain = np.zeros((3, 3))
            strain[i, j] = strain[j, i] = 1
            shear.append(strain)
        for scale, strains in [(1, diagonal), (2, shear), (4, [np.eye(3)])]:
            basis = np.column_stack([(xyz @ e).ravel() for e in strains])
            yield scale * k / mass[0], basis / np.linalg.norm(basis, axis=0)


def client_input(case):
    data = [len(case["Z"]), len(case["edges"]), case["k"], case["rest"]]
    for z, position in zip(case["Z"], case["xyz"], strict=True):
        data.extend([z, *position])
    for edge in case["edges"]:
        data.extend(edge)
    return " ".join(map(str, data))


def check(case, pins, client):
    xyz = np.array(case["xyz"], dtype=float)
    dim = xyz.size
    k = case["k"]
    output = subprocess.check_output([client], input=client_input(case), text=True)
    header, samples, matrix, frequencies, vectors = output.splitlines()
    linear, imaginary, count = map(int, header.split())
    h = np.array(matrix.split(), float).reshape(dim, dim)
    modes = np.array(vectors.split(), float).reshape(dim, count)
    freq = np.array(frequencies.split(), float)
    np.testing.assert_equal(linear, int(len(xyz) == 2))
    np.testing.assert_equal(imaginary, int(k < 0))
    np.testing.assert_equal(h, h.T)
    records = {
        (p["coordinate"], p["delta_angstrom"]): p for p in pins if "energy_ev" in p
    }
    expected = []
    for step in range(2 * dim + 1):
        key = (step // 2, (-1) ** step * 0.001) if step < 2 * dim else (-1, 0)
        record = records[key]
        expected.extend([record["energy_ev"], *np.ravel(record["force_ev_angstrom"])])
        positions = xyz.copy()
        if step < 2 * dim:
            positions.flat[key[0]] += key[1]
        virial = positions.T @ record["force_ev_angstrom"]
        expected.extend(virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
    samples = np.array(samples.split(), float)
    np.testing.assert_allclose(samples, expected, rtol=1e-9, atol=1e-12)

    exact, bound = curvature(case)
    groups, _ = check_modes(case, pins, h, freq, modes, exact, bound)
    return samples, h, freq, modes, groups, float(abs(h - exact).max())


def curvature(case):
    """Return Cartesian spring curvature and the archived FD error budget."""
    xyz = np.asarray(case["xyz"], dtype=float)
    dim = xyz.size
    k, rest = case["k"], case["rest"]
    exact = np.zeros((dim, dim))
    bound = np.full_like(exact, 1e-10)
    for i, j in case["edges"]:
        d = xyz[j] - xyz[i]
        r = np.linalg.norm(d)
        a = k * ((1 - rest / r) * np.eye(3) + rest * np.outer(d, d) / r**3)
        for p in (i, j):
            for q in (i, j):
                block = np.s_[3 * p : 3 * p + 3, 3 * q : 3 * q + 3]
                exact[block] += a if p == q else -a
                bound[block] += 6 * abs(k) * rest * 1e-6 / (r - 0.001) ** 3
    return exact, bound


def check_modes(case, pins, h, freq, modes, exact, bound, *, precomputed=False):
    """Check the projected eigenproblem for either source of curvature."""
    xyz = np.asarray(case["xyz"], dtype=float)
    mass = np.asarray(case["mass"])
    k = case["k"]
    count = freq.size
    np.testing.assert_equal(freq.shape, (count,))
    np.testing.assert_equal(modes.shape, (xyz.size, count))
    np.testing.assert_equal(np.isfinite(freq).all() and np.isfinite(modes).all(), True)
    np.testing.assert_equal(np.all(np.diff(freq) >= 0), True)
    np.testing.assert_array_less(abs(h - exact), bound)
    weights = np.repeat(np.sqrt(mass), 3)
    mw = np.outer(weights, weights)
    eps = np.max((bound / mw).sum(axis=1))
    groups = list(spectrum(xyz, mass, k))
    np.testing.assert_equal(count, sum(v.shape[1] for _, v in groups))
    np.testing.assert_allclose(modes.T @ modes, np.eye(count), atol=1e-12, rtol=0)
    if count:
        cart = modes / weights[:, None]
        gram = cart.T @ (np.repeat(mass, 3)[:, None] * cart)
        np.testing.assert_allclose(gram, np.eye(count), atol=1e-12, rtol=0)
        internal = np.column_stack([v for _, v in groups])
        projector = internal @ internal.T
        np.testing.assert_allclose(modes - projector @ modes, 0, atol=1e-12)
        residual = projector @ (h / mw) @ modes - modes * (freq * abs(freq) / CM**2)
        np.testing.assert_allclose(residual, 0, atol=1e-12)
    max_projector_error = 0.0
    first = 0
    for value, basis in groups:
        last = first + basis.shape[1]
        interval = value + np.array([-eps, eps])
        low, high = wavenumber(interval)
        np.testing.assert_array_less(low, freq[first:last])
        np.testing.assert_array_less(freq[first:last], high)
        gap = min(
            abs(value - other)
            for other in [0, *(v for v, _ in groups)]
            if other != value
        )
        cluster = modes[:, first:last]
        error = np.linalg.norm(cluster @ cluster.T - basis @ basis.T, ord=2)
        max_projector_error = max(max_projector_error, float(error))
        np.testing.assert_array_less(error, 2 * eps / (gap - eps))
        if precomputed:
            target = wavenumber(value)
            np.testing.assert_allclose(freq[first:last], target, rtol=1e-6, atol=0)
            np.testing.assert_array_less(error, 1e-7)
        first = last
    for pin in pins:
        if "pyscf" in pin:
            mode = np.ravel(pin["norm_mode"]) * weights
            np.testing.assert_allclose(abs(mode @ modes), 1, rtol=0, atol=1e-12)
            np.testing.assert_array_less(low, pin["frequency_cm"])
            np.testing.assert_array_less(pin["frequency_cm"], high)
    return groups, max_projector_error


def report(case, h, freq, modes, exact_error):
    print(
        json.dumps(
            {
                "id": case["id"],
                "max_error": exact_error,
                "frequencies": freq.tolist(),
                "modes": modes.tolist(),
                "hessian": h.tolist(),
            }
        )
    )


if __name__ == "__main__":
    records = spring_pins()
    for fixture in json.loads((HERE / "fd_hessian.json").read_text()):
        pins = records[fixture["id"]]
        samples, h, freq, modes, groups, error = check(fixture, pins, sys.argv[1])
        if len(sys.argv) > 2:
            other, matrix, values, vectors, _, _ = check(fixture, pins, sys.argv[2])
            weights = np.repeat(np.sqrt(fixture["mass"]), 3)
            mw = np.outer(weights, weights)
            for a, b in [
                (other, samples),
                (matrix, h),
                (matrix / mw, h / mw),
                (values, freq),
            ]:
                np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
            start = 0
            for _, basis in groups:
                end = start + basis.shape[1]
                a, b = vectors[:, start:end], modes[:, start:end]
                np.testing.assert_array_less(
                    np.linalg.norm(a @ a.T - b @ b.T, ord=2), 1e-9
                )
                start = end
        report(fixture, h, freq, modes, error)
