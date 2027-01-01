"""Check a full run against the reviewed PySCF table and draw both curves."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_results(path):
    results = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["series"], row["scan"], row["model"]
            if key in results:
                raise ValueError(f"Duplicate point {key}")
            results[key] = row
    return results


def check_density(row, electrons):
    """Return the occupied projector in an orthonormal basis."""
    p = np.asarray(row["P"])
    s = np.asarray(row["S"])
    factor = np.linalg.cholesky(s)
    occupied = factor.T @ p @ factor / 2
    if not (
        0 < row["cycles"] <= 300
        and 0 <= row["residual_Ha"] < 1e-8
        and 0 <= row["ao_residual_Ha"] < 1e-8
        and abs(row["ao_Ha"] - row["E_Ha"]) < 1e-9
        and row["gap_Ha"] > 0
        and abs(2 * np.trace(occupied) - electrons) < 1e-9
        and np.linalg.norm(occupied @ occupied - occupied) < 1e-9
    ):
        raise ValueError(f"Invalid RHF result for {row['series']} {row['scan']}")
    if row["model"] == "frozen":
        core = factor.T @ np.asarray(row["Pc"]) @ factor / 2
        if not (
            abs(np.trace(core) - 2) < 1e-9
            and np.linalg.norm(core @ core - core) < 1e-9
            and np.linalg.norm(occupied @ core - core) < 1e-9
        ):
            raise ValueError("The two frozen orbitals must stay doubly occupied")
    return occupied


def compare(results):
    curves = {}
    errors = {"chains": [], "frozen": [], "controls": []}
    with Path(__file__).with_name("reference.csv").open() as stream:
        for pin in csv.DictReader(stream):
            series, scan = pin["series"], pin["scan"]
            frozen = bool(pin["control_Ha"])
            row = results.pop((series, scan, "frozen" if frozen else "all"))
            total = row["E_Ha"]
            occupied = check_density(row, 16 if frozen else int(series[1:]))
            reference = float(pin["primary_Ha"])
            errors["frozen" if frozen else "chains"].append(abs(total - reference))
            if frozen:
                unconstrained = results.pop((series, scan, "all"))
                control = unconstrained["E_Ha"]
                relaxed = check_density(unconstrained, 16)
                errors["controls"].append(abs(control - float(pin["control_Ha"])))
                if not (
                    abs(row["offset_Ha"] - float(pin["offset_Ha"])) <= 1e-7
                    and abs(row["offset_Ha"] + row["active_Ha"] - total) < 1e-9
                    and abs(row["Enn_Ha"] + row["core_Ha"] - row["offset_Ha"]) < 1e-9
                    and control <= total + 1e-9
                    and np.linalg.norm(occupied - relaxed) < 1e-3
                ):
                    raise ValueError(f"Core, root or variational check failed at {series} {scan}")
            curves.setdefault(series, []).append((scan, total, reference))
            if not abs(total - reference) <= 1e-7:
                raise ValueError(f"{series} {scan} differs by {total - reference:.9g} Ha")
    if results or [len(group) for group in errors.values()] != [24, 18, 18]:
        raise ValueError("Expected exactly 42 primary totals and 18 controls")
    for label, differences in errors.items():
        print(f"{label} ({len(differences)} points)   max |ΔE| = {max(differences):.4g} Ha")
        if not all(error <= 1e-7 for error in differences):
            raise ValueError(f"{label} exceeds 1e-7 Ha")
    separations = []
    for column, code in enumerate(("Atomiverse", "PySCF"), 1):
        peaks = []
        for name in ("S10", "S11"):
            index, point = max(enumerate(curves[name], 1), key=lambda pair: pair[1][column])
            print(f"{code} {name} row {index} ({point[0]}°)   {point[column]:.12f} Ha")
            peaks.append(point[column])
        delta = 1000 * (peaks[0] - peaks[1])
        print(f"{code} out − in = {delta:+.8f} mHa   magnitude = {abs(delta):.8f} mHa")
        separations.append(delta)
    discrepancy = abs(separations[0] - separations[1])
    print(f"Separation discrepancy = {discrepancy:.4g} mHa")
    if not discrepancy <= 0.1:
        raise ValueError("TS separation discrepancy exceeds 0.1 mHa")
    return curves


def overlay(curves, output):
    fig, (chains, paths) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    zero = curves["S10"][-1][2]
    for (name, rows), color in zip(
        curves.items(), ("#2656a4", "#0b766d", "#ae5911", "#7448a0", "#2656a4", "#b34b27"), strict=True
    ):
        hydrogen = name.startswith("H")
        ax = chains if hydrogen else paths
        x = [float(r[0]) for r in rows] if hydrogen else range(1, len(rows) + 1)
        origin, scale = (0, 1) if hydrogen else (zero, 1000)
        ax.plot(x, [(r[1] - origin) * scale for r in rows], color=color, label=name, lw=2)
        ax.plot(x, [(r[2] - origin) * scale for r in rows], "o", color=color, markerfacecolor="white", markersize=5)
    chains.set(
        title="Uniform hydrogen chains",
        xlabel="Spacing (Å)",
        ylabel="Total energy (Ha)",
        xticks=[float(r[0]) for r in curves["H6"]],
    )
    paths.set(
        title="Diazene with two fixed core orbitals",
        xlabel="Table row (cis-like to trans-like)",
        ylabel="Energy above PySCF S10 row 9 (mHa)",
        xticks=range(1, 10),
    )
    for ax in (chains, paths):
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, ncols=2)
    fig.suptitle("RHF / STO-3G    ·    Atomiverse lines and PySCF circles", fontweight="bold")
    fig.savefig(output, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    overlay(compare(load_results(args.results)), args.figure)
