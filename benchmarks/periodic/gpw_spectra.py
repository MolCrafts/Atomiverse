"""Compare atv_periodic_dft GPW spectra with offline CP2K pins."""

import argparse
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.framework.comparison import compare_values
from benchmarks.scf.hf import HARTREE_IN_EV

SIGMA = 0.025  # Ha, Dos default
SI_WEIGHTS = {"si-weighted": [1, 3], "si-moderate": [2, 3], "si-changed": [3, 1]}
PINS = Path(__file__).resolve().parents[2] / "regressions/gpw/bands-dos/cp2k.json"


GRID_FREEZES = {"na-path", "na-long-path", "na-mesh"}


def inputs(case, pin):
    """Physical inputs shared by the native and Python participants."""
    na = case.startswith("na")
    if na:
        cutoff = 600 if "fine" in case or "tight" in case else 150
        model = ("PADE", cutoff, 1e-6, 80)
        kind = (11, "DZVP-MOLOPT-SR-GTH", "GTH-PBE-q9")
        atoms = [(22.99, 0, 0, 0), (22.99, 2.1125, 2.1125, 2.1125)]
        x = z = 4.225
    else:
        model = ("PBE", 150, 1e-8, 60)
        kind = (14, "DZVP-MOLOPT-GTH", "GTH-PBE-q4")
        z = 5.43
        x = z / math.sqrt(2) if "archive" in case else 3.83959
        atoms = [
            (28.085, a * x, b * x, c * z)
            for a, b, c in [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0, 0.25), (0, 0.5, 0.75)]
        ]
    weights = []
    points = []
    if len(pin["weight_kfrac"]) == 2:
        # Independent inputs. CP2K supplies the normalized reference only.
        weights = SI_WEIGHTS[case]
        points = [(0, 0, 0), (0.25, 0.25, 0.25)]
    samples = ((3 if na else 4) + int("long" in case)) if "path" in case else 0
    return (
        model,
        kind,
        atoms,
        (x, x, z),
        {
            "eps_default": 1e-12 if "tight" in case else 1e-7,
            "k_mesh": (2, 2, 2),
            "k_points": points,
            "k_point_weights": weights,
            "n_alpha": 8 if case.startswith("uks") else 0,
            "n_beta": 8 if case.startswith("uks") else 0,
            "degauss_ry": 0.02 if na else 0,
            "extra_bands": 4 if na else 0,
            "mix": 0.4 if na else 0.5,
            "local_pp_on_grid": not na or case.endswith("-grid"),
        },
        samples,
        16 if na else 12,
    )


def deck(case, pin, backend="cpu"):
    method = {"cpu": "gpw", "cuda": "gpw.cuda"}[backend]
    model, kind, atoms, (x, y, z), settings, samples, levels = inputs(case, pin)
    number, basis, potential = kind
    occ = 9 if number == 11 else 8
    mesh = pin["weight_kfrac"]
    points = settings["k_points"]
    fields = [
        method,
        *model,
        int(bool(settings["n_alpha"])),
        len(atoms),
        x,
        0,
        0,
        0,
        y,
        0,
        0,
        0,
        z,
    ]
    for atom in atoms:
        fields.extend([number, *atom])
    fields.extend(
        [
            potential,
            basis,
            settings["eps_default"],
            6,
            1e-4,
            1,
            "default",
            "default",
            0,
            0,
            *settings["k_mesh"],
            2 * occ,
            0,
            0,
            0,
            0,
            "full" if points else "inversion",
            len(mesh),
        ]
    )
    for row in mesh:
        fields.extend(row)
    if not settings["local_pp_on_grid"]:
        fields.append("analytic_local")
    if points:
        fields.extend(["general", len(points)])
        for point, w in zip(points, settings["k_point_weights"], strict=True):
            fields.extend([*point, w])
    fields.extend(
        [
            "spectra",
            samples,
            levels,
            settings["n_alpha"] or occ,
            settings["n_beta"] or occ,
            settings["degauss_ry"],
            settings["extra_bands"],
            settings["mix"],
        ]
    )
    return " ".join(map(str, fields)) + "\n"


def run(binary, case, pin, backend):
    start = time.perf_counter()
    proc = subprocess.run(
        [binary],
        input=deck(case, pin, backend),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    seconds = time.perf_counter() - start
    records = defaultdict(list)
    counts = []
    for line in proc.stdout.splitlines():
        if line.startswith("ATV_"):
            label, *values = line.split()
            records[label].append(list(map(float, values)))
        elif line.startswith("SCF_ITERATIONS "):
            counts.append(int(line.split(maxsplit=1)[1]))
    if len(counts) != 1:
        raise ValueError(f"{case}: expected one SCF_ITERATIONS line, got {len(counts)}")
    return {
        "case": case,
        "backend": backend,
        "seconds": seconds,
        "iterations": counts[0],
        "records": records,
    }


def parity(case, records, cpu):
    """Compare every spectral value and require exact spin and edge identities."""
    path = "path" in case
    rows = "ATV_PATH" if path else "ATV_MESH"
    summary = "ATV_BANDS" if path else "ATV_DOS"
    labels = {rows, summary, "ATV_EDGES", "ATV_QUADRATURE"}
    if not path:
        labels.add("ATV_BIN")
    if case in SI_WEIGHTS:
        labels.add("ATV_OCCUPIED")
    failures = []
    for key in sorted(labels):
        actual, reference = records.get(key), cpu.get(key)
        if not compare_values(actual, reference, 1e-12, 1e-9)["pass"]:
            failures.append(key)
            continue
        a, b = np.asarray(actual), np.asarray(reference)
        if key == rows and not np.array_equal(a[:, 0], b[:, 0]):
            failures.append(key)
        if path and key in (summary, "ATV_EDGES"):
            start = 3 if key == summary else 2
            if not np.array_equal(a[:, start:], b[:, start:]):
                failures.append(key)
    return failures


def gaussian_integral(levels, weights, lower, upper):
    """Spin-paired Gaussian area, subtracting survival functions in the right tail."""
    scale = math.sqrt(2) * SIGMA
    return math.fsum(
        weight
        * (
            math.erfc((lower - e) / scale) - math.erfc((upper - e) / scale)
            if e < lower
            else math.erfc((e - upper) / scale) - math.erfc((e - lower) / scale)
        )
        for weight, row in zip(weights, levels, strict=True)
        for e in row
    )


def panel_bound(levels, weights, grid, cutoff):
    """Integrate the linear interpolation error bound over each clipped panel."""
    stop = np.searchsorted(grid, cutoff)
    h = np.diff(grid[: stop + 1])
    q = np.minimum(h, cutoff - grid[: len(h)])
    z = (grid[: len(h) + 1, None, None] - np.asarray(levels)) / SIGMA
    curvature = np.abs(z**2 - 1) * np.exp(-0.5 * z**2)
    maxima = np.maximum(curvature[:-1], curvature[1:])
    # Interior extrema of |(z²-1) exp(-z²/2)| occur at 0 and ±sqrt(3).
    for t in (-math.sqrt(3), 0, math.sqrt(3)):
        inside = (z[:-1] <= t) & (t <= z[1:])
        np.maximum(
            maxima, abs(t * t - 1) * math.exp(-0.5 * t * t), out=maxima, where=inside
        )
    m = 2 * (maxima.sum(axis=2) @ weights) / (SIGMA**3 * math.sqrt(2 * math.pi))
    # Allow eight rounding operations per level and bin, scaled by total mass.
    rounding = (
        8
        * np.finfo(float).eps
        * (np.size(levels) + len(grid))
        * 2
        * np.shape(levels)[1]
    )
    return math.fsum(m * q**2 * (h / 4 - q / 6)) + rounding


def gaussian_window(levels, weights, grid, cutoff):
    """Integrate the spin-degenerate Si spectrum and bound linear interpolation."""
    integral = gaussian_integral(levels, weights, grid[0], cutoff)
    # The interpolation error kernel is bounded by h²/8 even on the
    # clipped interval. Bound curvature only up to its right grid point.
    h = np.diff(grid).max()
    right = grid[min(np.searchsorted(grid, cutoff), len(grid) - 1)]
    z = (right - np.asarray(levels)) / SIGMA
    slope = -z * np.exp(-0.5 * z**2)
    peak = math.exp(-0.5)
    # Total variation of -z exp(-z²/2) from -infinity, turning at ±1.
    variation = np.where(
        z < -1, slope, np.where(z < 1, 2 * peak - slope, 4 * peak + slope)
    )
    curvature = (
        2 * np.dot(weights, variation.sum(axis=1)) / (math.sqrt(2 * math.pi) * SIGMA**2)
    )
    return integral, h**2 * curvature / 8


def check(case, records, pin, grid_energy_ha=None):
    """Evaluate external and historical gates separately, with no energy alignment."""
    path = "path" in case
    na = case.startswith("na")
    uks = case.startswith("uks")
    ref = pin["bands"]
    shapes = {
        "ATV_QUADRATURE": (len(pin["weight_kfrac"]), 4),
        "ATV_EDGES": (1, 6 if path else 2),
    }
    if path:
        shapes["ATV_BANDS"] = (1, 5)
        shapes["ATV_PATH"] = (len(ref), 4 + (16 if na else 12))
    else:
        shapes["ATV_DOS"] = (1, 6 if uks else 4)
        shapes["ATV_MESH"] = (len(ref), 4 + (18 if na else 52))
        shapes["ATV_BIN"] = (400, 4 if uks else 2)
    if case in SI_WEIGHTS:
        shapes["ATV_OCCUPIED"] = (2, 1)
    for label, shape in shapes.items():
        data = np.asarray(records.get(label))
        if (
            data.shape != shape
            or data.dtype.kind not in "fiu"
            or not np.isfinite(data).all()
        ):
            raise ValueError(f"{case}: expected finite {label} with shape {shape}")
    if extra := records.keys() - shapes.keys():
        raise ValueError(f"{case}: unexpected records {sorted(extra)}")
    (summary,) = records["ATV_BANDS" if path else "ATV_DOS"]
    energy, mu, gap, *details = summary
    rows = np.asarray(records["ATV_PATH" if path else "ATV_MESH"])
    levels = np.asarray([r["energy_ev"] for r in ref]) / HARTREE_IN_EV
    # CP2K prints occupied + SCF ADDED_MOS + path ADDED_MOS. The archived
    # path requests only the lowest 12 Si or 16 Na bands. DOS uses all AOs.
    count = rows.shape[1] - 4 if path else levels.shape[1]
    values = rows[:, 4:]
    delta = compare_values(values[:, :count], levels[:, :count], 1e-3, 0)
    mesh = np.asarray(records["ATV_QUADRATURE"])
    diagnostics = {}
    checks = {
        "quadrature": compare_values(mesh, pin["weight_kfrac"], 1e-12, 0)["pass"]
        and abs(mesh[:, 0].sum() - 1) <= 1e-12,
        "energy": abs(energy - pin["energy_ha"]) <= 1e-3,
        "spin": compare_values(rows[:, 0], [r["spin"] for r in ref], 0, 0)["pass"],
        "k": compare_values(rows[:, 1:4], [r["k"] for r in ref], 5e-9, 0)["pass"],
        "levels": delta["pass"],
        "sorted": np.all(np.diff(values, axis=1) >= 0),
    }
    if uks:
        checks["closed_shell"] = np.max(np.abs(values[::2] - values[1::2])) < 1e-6
    if na:
        checks["fermi"] = abs(mu - pin["fermi_ha"]) <= (0.05 if path else 0.02)
        if case in GRID_FREEZES:
            diagnostics["grid_energy_ha"] = grid_energy_ha
            checks["historical_freeze"] = grid_energy_ha is not None and abs(
                grid_energy_ha + 92.126330608378
            ) <= (1e-3 if path else 1e-4)
    if path:
        if na:
            # Band indices are one-based in the CP2K printout. Compare the
            # full set, including any crossing beyond the requested levels.
            def crossings(spectrum, fermi):
                return 1 + np.flatnonzero(
                    (spectrum.min(axis=0) < fermi) & (fermi < spectrum.max(axis=0))
                )

            expected = crossings(levels, pin["fermi_ha"])
            checks["crossing"] = np.array_equal(expected, [9, 10]) and np.array_equal(
                crossings(values, mu), expected
            )
        else:
            vbm, cbm = details
            (edges,) = records["ATV_EDGES"]
            spins = 2 if uks else 1
            occupied = values[:, 7].reshape(-1, spins)
            empty = values[:, 8].reshape(-1, spins)
            local = (empty - occupied) * HARTREE_IN_EV
            checks["gamma_extrema"] = (
                vbm == cbm == 0
                and np.all(occupied.argmax(axis=0) == 0)
                and np.all(empty.argmin(axis=0) == 0)
            )
            checks["edges"] = (
                edges[2:] == [vbm, cbm, 7, 8]
                and compare_values(
                    edges[:2], [occupied.max(), empty.min()], 1e-12, 1e-9
                )["pass"]
            )
            checks["local_gaps"] = np.all(local > 0)
            checks["gamma_gap"] = np.all(abs(local[0] - 0.893516) <= 0.05)
            spin_gaps = (empty.min(axis=0) - occupied.max(axis=0)) * HARTREE_IN_EV
            checks["path_gap"] = abs(gap * HARTREE_IN_EV - 0.893516) <= 0.05 and np.all(
                abs(spin_gaps - 0.893516) <= 0.05
            )
    else:
        bins = np.asarray(records["ATV_BIN"])
        checks["grid"] = np.all(np.diff(bins[:, 0]) > 0)
        curves = bins[:, 1:]
        checks["density"] = np.all(curves >= 0) and np.all(curves.max(axis=0) > 0)
        occupations = np.asarray(pin["dos_ha_density_occupation"])[:, 2::2].sum(axis=0)
        checks["occupation"] = compare_values(
            occupations, [8, 8] if uks else [18 if na else 16], 1e-6, 0
        )["pass"]
        checks["integral"] = abs(details[0] - occupations.sum()) <= (2 if na else 1.5)
        if case in SI_WEIGHTS:
            weights = mesh[:, 0]
            pinned = np.asarray(pin["weight_kfrac"])[:, 0]
            expected = np.asarray(SI_WEIGHTS[case]) / sum(SI_WEIGHTS[case])
            checks["quadrature"] &= (
                np.all(weights > 0)
                and compare_values(weights, expected, 1e-12, 0)["pass"]
            )
            checks["k"] &= compare_values(rows[:, 1:4], mesh[:, 1:], 1e-12, 0)["pass"]
            checks["spin"] &= np.all(rows[:, 0] == 1)
            columns = np.asarray(records["ATV_OCCUPIED"])[:, 0]
            filled = np.asarray([row["occupation"] for row in ref])
            checks["occupations"] = (
                np.all(columns == 8)
                and filled.shape == levels.shape
                and np.array_equal(filled, 2 * (np.arange(count) < columns[:, None]))
                and np.all(np.diff(levels, axis=1) >= 0)
            )
            electrons = 2 * np.dot(weights, columns)
            band_count = np.dot(pinned, filled.sum(axis=1))
            checks["weighted_electrons"] = (
                abs(electrons - 16) <= 1e-12 and abs(band_count - 16) <= 1e-12
            )
            grid = bins[:, 0]
            checks["grid"] &= compare_values(
                grid,
                np.linspace(
                    values.min() - 4 * SIGMA, values.max() + 4 * SIGMA, len(grid)
                ),
                1e-12,
                0,
            )["pass"]
            upper = records["ATV_EDGES"][0][0]
            checks["vbm"] = abs(upper - values[:, 7].max()) <= 1e-12
            # Integrate the emitted curve independently of the native clients.
            clipped = np.minimum(grid, upper)
            density = np.interp(clipped, grid, bins[:, 1])
            sampled = np.dot(np.diff(clipped), (density[:-1] + density[1:]) / 2)
            checks["sampled_integral"] = math.isclose(
                sampled, details[0], rel_tol=len(grid) * np.finfo(float).eps
            )
            exact, variation = gaussian_window(values, weights, grid, upper)
            bound = min(variation, panel_bound(values, weights, grid, upper))
            residual = details[0] - exact
            checks["finite_window"] = (
                grid[0] < upper <= grid[-1] and abs(residual) <= bound
            )

            # CP2K prints only the lowest bands. Bound missing tails by the
            # last printed level at each k, independently of the ATV spectrum.
            edge = levels[:, 7].max()
            cp_lower = levels.min() - 4 * SIGMA
            missing = values.shape[1] - count
            diagnostics.update(
                cp2k_electrons=float(occupations.sum()),
                cp2k_band_electrons=band_count,
                cp2k_to_vbm=gaussian_integral(levels, pinned, -math.inf, edge),
                cp2k_window=gaussian_integral(levels, pinned, cp_lower, edge),
                cp2k_tail_bound=missing
                * gaussian_integral(levels[:, -1:], pinned, -math.inf, edge),
                weighted_electrons=electrons,
                integral=details[0],
                historical_interval_pass=bool(checks["integral"]),
                analytic=exact,
                bound=bound,
                residual=residual,
            )
        if not na:
            checks["mesh_gap"] = gap * HARTREE_IN_EV >= 0.1
        if uks:
            checks["spin_integrals"] = compare_values(details[1:], occupations, 1.5, 0)[
                "pass"
            ]
            checks["closure"] = abs(sum(details[1:]) - details[0]) <= 0.05
    return {
        "failures": [key for key, ok in checks.items() if not ok],
        **diagnostics,
        "energy_error_ha": energy - pin["energy_ha"],
        "level_error_ha": delta["max_abs_error"],
    }


# These inputs reproduce gpw-na-coarse-spectrum. Partition by input before
# running either client so unexpected results cannot change group membership.
NA_DISCREPANCIES = {
    "na-mesh": {"energy", "levels"},
    "na-path": {"energy", "levels"},
    "na-long-path": {"energy", "levels"},
    "na-fine-path": {"levels"},
}


def group_cases(cases, group):
    """Keep the pin order and separate the known Na inputs before comparison."""
    return [
        name
        for name in cases
        if (name in NA_DISCREPANCIES) == (group == "na-discrepancies")
    ]


def spectral_cases(cases, selected):
    """Pair each previously passing sodium grid calculation with its analytic run."""
    runs = {name: cases[name] for name in selected or cases}
    for name in (
        "na-fine-mesh",
        "na-tight-path",
        "na-tight-long-path",
        "na-tight-mesh",
    ):
        if name in runs:
            runs[name + "-grid"] = runs[name]
    return runs


def classify_failures(case, report):
    """Label historical misses and apply the finite-window Si policy."""
    failures = set(report["failures"])
    historical = (
        {"integral"} if case == "si-changed" else NA_DISCREPANCIES.get(case, set())
    )
    report["historical_failures"] = sorted(historical & failures)
    if case == "si-changed":
        failures.discard("integral")
    report["matched_failures"] = sorted(failures)


if __name__ == "__main__":
    pins = json.loads(PINS.read_text())
    cases = {
        Path(p["input"]).stem: p for p in pins if p["input"].startswith("gpw-spectra/")
    }
    for name, band_pin, dos_pin in zip(
        ("si", "uks", "na"), pins[:3], pins[3:6], strict=True
    ):
        cases[name + "-long-path"] = band_pin
        # The archived DOS decks print histograms only. Their matched mesh
        # decks supply the additional frozen eigenvalue rows.
        mesh = cases[name + "-mesh"]
        if mesh["weight_kfrac"] != dos_pin["weight_kfrac"]:
            raise ValueError("DOS and supplemental mesh differ")
        cases[name + "-mesh"] = {**dos_pin, "bands": mesh["bands"]}
        if name != "na":
            for kind in ("mesh", "path"):
                cases[f"{name}-archive-{kind}"] = cases[f"{name}-{kind}"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "binary", type=Path, help="Native client path or python for atomiverse.gpw"
    )
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("cases", nargs="*", help=", ".join(cases))
    parser.add_argument(
        "--cpu-records", type=Path, help="CPU JSON lines for FP64 parity"
    )
    parser.add_argument(
        "--group",
        choices=("matched", "na-discrepancies"),
        help="Run a fixed subset of the decks with the same checks as the full run",
    )
    args = parser.parse_args()
    if args.group:
        if args.cases:
            parser.error("Choose either --group or individual case names")
        args.cases = group_cases(cases, args.group)
        if not args.cases:
            parser.error("No cases in the requested group")
    participant = partial(run, args.binary)
    if str(args.binary) == "python":
        if args.backend != "cpu":
            parser.error("The GPW Python participant requires the CPU backend")
        os.environ.setdefault("ATV_LOG_LEVEL", "warn")
        from benchmarks.periodic.gpw_spectra_python import run_python

        participant = run_python
    if unknown := set(args.cases) - cases.keys():
        parser.error(f"Unknown spectral cases: {sorted(unknown)}")
    runs = spectral_cases(cases, args.cases)
    cpu = {}
    if args.cpu_records:
        for line in args.cpu_records.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("backend", "cpu") != "cpu" or entry["case"] in cpu:
                parser.error(f"Expected one CPU record for {entry['case']}")
            cpu[entry["case"]] = entry["records"]
        if missing := runs.keys() - cpu.keys():
            parser.error(f"Missing CPU cases: {sorted(missing)}")
    failed = False
    with ThreadPoolExecutor(max_workers=1 if args.backend == "cuda" else 8) as pool:
        jobs = {
            c: pool.submit(participant, c, pin, args.backend) for c, pin in runs.items()
        }
        grid_jobs = {
            c: pool.submit(participant, c + "-grid", cases[c], args.backend)
            for c in jobs
            if c in GRID_FREEZES
        }
        for case, job in jobs.items():
            result = job.result()
            pin = runs[case]
            grid_energy = None
            if case in grid_jobs:
                grid = grid_jobs[case].result()["records"]
                grid_energy = grid["ATV_BANDS" if "path" in case else "ATV_DOS"][0][0]
            report = check(case, result["records"], pin, grid_energy)
            if args.cpu_records:
                report["failures"].extend(parity(case, result["records"], cpu[case]))
            if case == "si-moderate":
                wrong = check(case, result["records"], cases["si-weighted"])
                report["wrong_weight_failures"] = wrong["failures"]
                if (
                    "quadrature" not in wrong["failures"]
                    or "energy" not in wrong["failures"]
                    or "levels" not in wrong["failures"]
                ):
                    report["failures"].append("negative_control")
            classify_failures(case, report)
            failed |= bool(report["matched_failures"])
            print(
                json.dumps(dict(**result, **report, cp2k=pin["cp2k"]), allow_nan=False)
            )
    raise SystemExit(int(failed))
