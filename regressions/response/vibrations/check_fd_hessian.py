"""Compare a standalone fd_hessian client with pinned samples and closed forms."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
# CODATA 2014 eV/Å²/amu to squared cm⁻¹ (the Hartree and Bohr cancel).
CM = np.sqrt(1.6021766208e-19 * 1e20 * 6.022140857e26) / (2 * np.pi * 29979245800)


def spring_pins(name="fd_hessian", suffixes=("",)):
    """Group the OpenMM samples and PySCF mode pins by spring fixture."""
    pins = {}
    for suffix in suffixes:
        for line in (HERE / f"{name}_openmm{suffix}.jsonl").read_text().splitlines():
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


def richardson(d):
    coarse = (4 * d[1] - d[0]) / 3
    fine = (4 * d[2] - d[1]) / 3
    np.testing.assert_allclose(coarse, fine, rtol=0, atol=1e-8)
    return fine, abs(fine - coarse)


def refined_curvature(case, records, xyz):
    """Recover the symmetric matrix supplied to PySCF and its FD error budget."""
    dim = xyz.size
    differences = []
    for step in 0.001 / np.array(case["refinement"]):
        columns = []
        for j in range(dim):
            minus, plus = (
                np.ravel(records[j, s]["force_ev_angstrom"]) for s in (-step, step)
            )
            columns.append((minus - plus) / (2 * step))
        differences.append(np.column_stack(columns))
    fine, change = richardson(differences)
    exact = (fine + fine.T) / 2
    bound = 4 * abs(differences[0] - differences[1]) / 3 + 2 * change + 1e-9
    bound = (bound + bound.T) / 2
    return exact, bound


def reference(case, records, xyz):
    """All bounds depend only on the deck and independent samples."""
    exact, bound = refined_curvature(case, records, xyz)
    if "charge" not in case:
        analytic = np.zeros_like(exact)
        remainder = np.full_like(exact, 1e-9)
        step = 0.001
        if "angle" in case:
            i, j, k = case["angle"]
            a, b = xyz[i] - xyz[j], xyz[k] - xyz[j]
            ra, rb = np.linalg.norm(a), np.linalg.norm(b)
            u, v = a / ra, b / rb
            c = u @ v
            g = np.zeros_like(xyz)
            g[i] = (c * u - v) / ra
            g[k] = (c * v - u) / rb
            g[j] = -g[i] - g[k]
            analytic += case["angle_k"] * np.outer(g, g) / (1 - c * c)
            # Cauchy bound for this equilibrium angle (see REFERENCE.md).
            if min(ra, rb) < 2 - 1e-12 or abs(c) > 0.48 + 1e-12:
                raise ValueError("angle outside the certified derivative bound")
            remainder += 5 * case["angle_k"] * step**2 / 0.2**3
        for i in range(len(xyz)):
            for j in range(i + 1, len(xyz)):
                d = xyz[j] - xyz[i]
                r = np.linalg.norm(d)
                if [i, j] in case["edges"]:
                    longitudinal = case["k"]
                    transverse = longitudinal * (1 - case["rest"] / r)
                    error = (
                        6 * abs(longitudinal) * case["rest"] * step**2 / (r - step) ** 3
                    )
                elif "epsilon" in case and r < case["cutoff"]:
                    x = (case["sigma"] / r) ** 6
                    scale = 24 * case["epsilon"] * x / r**2
                    longitudinal = scale * (26 * x - 7)
                    transverse = scale * (1 - 2 * x)
                    radius = r - step
                    fourth = sum(
                        p
                        * (p + 2)
                        * ((p + 4) * (p + 6) + 6 * (p + 4) + 3)
                        * (case["sigma"] / radius) ** p
                        for p in (6, 12)
                    )
                    error = 4 * case["epsilon"] * fourth * step**2 / (6 * radius**4)
                else:
                    continue
                block = (
                    transverse * np.eye(3)
                    + (longitudinal - transverse) * np.outer(d, d) / r**2
                )
                for p in (i, j):
                    for q in (i, j):
                        index = np.s_[3 * p : 3 * p + 3, 3 * q : 3 * q + 3]
                        analytic[index] += block if p == q else -block
                        remainder[index] += error
        np.testing.assert_allclose(exact, analytic, atol=1e-8, rtol=0)
        exact = analytic
        bound = np.minimum(bound, remainder)
    return exact, bound


def pinned_spectrum(pin, weights, eps):
    dim = len(weights)
    freq = np.array(pin["frequency_cm"])
    values = freq * abs(freq) / CM**2
    np.testing.assert_equal(np.isfinite(freq).all(), True)
    basis = np.array(pin["norm_mode"]).reshape(len(freq), dim).T * weights[:, None]
    np.testing.assert_equal(len(freq), dim - (5 if dim // 3 == 2 else 6))
    for indices in np.split(
        np.arange(len(freq)), np.flatnonzero(np.diff(values) > 4 * eps) + 1
    ):
        yield values[indices], basis[:, indices]


def check(case, pins, client, reverse=False):
    general = "refinement" in case
    xyz = np.array(case["xyz"], dtype=float)
    mass = np.array(case["mass"])
    dim = xyz.size
    k, rest = case["k"], case["rest"]
    data = [len(mass), len(case["edges"]), k, rest]
    args = [client]
    rows = np.arange(len(mass))
    if reverse:
        rows = rows[::-1]
    if general:
        args.append("general")
        cutoff = case.get("cutoff", 0)
        alpha = (
            np.sqrt(-np.log(2 * case["ewald_tol"])) / cutoff if "charge" in case else 0
        )
        data.extend(
            [
                case["side"],
                cutoff,
                0.0005 if reverse else 0.5,
                case.get("epsilon", 0),
                case.get("sigma", 0),
                alpha,
                case.get("angle_k", 0),
                case.get("theta", 0),
            ]
        )
    charges = case.get("charge", np.zeros(len(rows)))
    for i in rows:
        data.extend([case["Z"][i], *xyz[i]])
        if general:
            data.extend([7 + 3 * (len(rows) - i), charges[i]])
    for edge in case["edges"]:
        data.extend(rows[edge])
    if "angle" in case:
        data.extend(rows[case["angle"]])
    output = subprocess.check_output(args, input=" ".join(map(str, data)), text=True)
    header, samples, matrix, frequencies, vectors, *refined = output.splitlines()
    linear, imaginary, count = map(int, header.split())
    h = np.array(matrix.split(), float).reshape(dim, dim)
    modes = np.array(vectors.split(), float).reshape(dim, count)
    freq = np.array(frequencies.split(), float)
    np.testing.assert_equal(linear, int(len(mass) == 2))
    samples = np.array(samples.split(), float).reshape(2 * dim + 1, dim + 7)
    for values in (samples, h, modes, freq):
        np.testing.assert_equal(np.isfinite(values).all(), True)
    if reverse:
        # Undo the input permutation on both displacement steps and force rows.
        order = np.arange(dim).reshape(-1, 3)[rows].ravel()
        steps = np.arange(2 * dim).reshape(dim, 2)[order].ravel()
        samples = samples[np.r_[steps, -1]][:, np.r_[0, order + 1, dim + 1 : dim + 7]]
        h = h[np.ix_(order, order)]
        modes = modes[order]
    np.testing.assert_equal(
        imaginary, np.count_nonzero(freq < 0) if general else int(k < 0)
    )
    np.testing.assert_equal(h, h.T)
    np.testing.assert_equal(np.all(np.diff(freq) >= 0), True)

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
        if "strain" in case:
            energy = np.array(record["strain_ev"]).reshape(6, 3, 2)
            slopes = (energy[:, :, 1] - energy[:, :, 0]) / (
                2 * np.array(case["strain"])
            )
            slopes[3:] = (slopes[3:] - slopes[[0, 0, 1]] - slopes[[1, 2, 2]]) / 2
            virial, _ = richardson(slopes.T)
            expected.extend(virial)
        else:
            virial = positions.T @ record["force_ev_angstrom"]
            expected.extend(virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
    expected = np.array(expected).reshape(samples.shape)
    np.testing.assert_equal(np.isfinite(expected).all(), True)
    np.testing.assert_allclose(
        samples[:, : dim + 1], expected[:, : dim + 1], rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(
        samples[:, dim + 1 :],
        expected[:, dim + 1 :],
        rtol=1e-9,
        atol=1e-8 if "strain" in case else 1e-12,
    )

    observations = [samples[:, : dim + 1]]
    for line, factor in zip(refined, case.get("refinement", [1])[1:], strict=True):
        measured = np.array(line.split(), float).reshape(2 * dim, dim + 1)
        if reverse:
            measured = measured[steps][:, np.r_[0, order + 1]]
        reference_rows = [
            records[j, sign * 0.001 / factor] for j in range(dim) for sign in (1, -1)
        ]
        expected_rows = [
            [p["energy_ev"], *np.ravel(p["force_ev_angstrom"])] for p in reference_rows
        ]
        np.testing.assert_allclose(measured, expected_rows, rtol=1e-9, atol=1e-12)
        observations.append(measured)

    # Also check the actual stencil independently of its truncation error.
    forces = samples[:-1, 1 : dim + 1]
    stencil = (forces[1::2] - forces[::2]) / 0.002
    np.testing.assert_allclose(h, (stencil + stencil.T) / 2, rtol=1e-12, atol=1e-12)
    if general:
        exact, bound = reference(case, records, xyz)
    else:
        exact, bound = curvature(case)
    groups, _ = check_modes(case, pins, h, freq, modes, exact, bound)
    return (
        samples,
        h,
        freq,
        modes,
        groups,
        float(abs(h - exact).max()),
        np.vstack(observations),
    )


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
    general = "refinement" in case
    np.testing.assert_array_less(abs(h / mw - exact / mw), bound / mw)
    if general:
        (pin,) = [p for p in pins if "pyscf" in p]
        groups = list(pinned_spectrum(pin, weights, eps))
    else:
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
        if general:
            gap = min(
                (
                    np.min(abs(value[:, None] - other))
                    for other, _ in groups
                    if other is not value
                ),
                default=np.inf,
            )
        else:
            gap = min(
                abs(value - other)
                for other in [0, *(v for v, _ in groups)]
                if other != value
            )
        cluster = modes[:, first:last]
        error = np.linalg.norm(cluster @ cluster.T - basis @ basis.T, ord=2)
        max_projector_error = max(max_projector_error, float(error))
        np.testing.assert_array_less(
            error, 1e-12 if np.isinf(gap) else 2 * eps / (gap - eps)
        )
        if precomputed:
            target = wavenumber(value)
            np.testing.assert_allclose(freq[first:last], target, rtol=1e-6, atol=0)
            np.testing.assert_array_less(error, 1e-7)
        first = last
    for pin in pins:
        if not general and "pyscf" in pin:
            mode = np.ravel(pin["norm_mode"]) * weights
            np.testing.assert_allclose(abs(mode @ modes), 1, rtol=0, atol=1e-12)
            np.testing.assert_array_less(low, pin["frequency_cm"])
            np.testing.assert_array_less(pin["frequency_cm"], high)
    return groups, max_projector_error


def report(case_id, h, freq, modes, exact_error):
    print(
        json.dumps(
            {
                "id": case_id,
                "max_error": exact_error,
                "frequencies": freq.tolist(),
                "modes": modes.tolist(),
                "hessian": h.tolist(),
            }
        )
    )


if __name__ == "__main__":
    for name, deck in [
        ("fd_hessian", HERE / "fd_hessian.json"),
        (
            "fd_hessian_general",
            HERE.parents[2] / "tools/openmm_oracle/inputs/fd_hessian_general.json",
        ),
    ]:
        suffixes = [""] if name == "fd_hessian" else ["", "_half", "_quarter"]
        records = spring_pins(name, suffixes)
        for fixture in json.loads(deck.read_text()):
            pins = records[fixture["id"]]
            weights = np.repeat(np.sqrt(fixture["mass"]), 3)
            mw = np.outer(weights, weights)
            forward = None
            for reverse in [False, True] if "refinement" in fixture else [False]:
                samples, h, freq, modes, groups, error, observed = check(
                    fixture, pins, sys.argv[1], reverse
                )
                if reverse:
                    np.testing.assert_allclose(h, forward, rtol=1e-9, atol=1e-12)
                else:
                    forward = h
                for client in sys.argv[2:]:
                    other, matrix, values, vectors, _, _, replay = check(
                        fixture, pins, client, reverse
                    )
                    np.testing.assert_allclose(
                        replay[:, 0], observed[:, 0], rtol=1e-9, atol=0
                    )
                    for actual, reference_values in [
                        (replay[:, 1:], observed[:, 1:]),
                        (other[:, -6:], samples[:, -6:]),
                    ]:
                        # Apply the resolution floor to the difference only.
                        strict = (reference_values == 0) | (
                            abs(actual - reference_values) > 1e-12
                        )
                        np.testing.assert_allclose(
                            actual[strict], reference_values[strict], rtol=1e-9, atol=0
                        )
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
                report(
                    fixture["id"] + ("-reversed" if reverse else ""),
                    h,
                    freq,
                    modes,
                    error,
                )
