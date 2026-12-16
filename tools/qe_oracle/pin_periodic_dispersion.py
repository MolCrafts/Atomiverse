"""QE 7.6 pins for the PW dispersion cases: regressions/pw/periodic-dispersion
(periodic PBE-D3) and regressions/pw/d2-dispersion (Grimme D2).

``capture`` parses completed pw.x runs (``<case>.out`` next to each
``<case>.in``) into pins.jsonl; ``check`` compares native records to the pins,
totals and dispersion corrections (each ``<geometry>-<model>`` case minus its
``<geometry>-off`` twin, and an ATM case minus its two-body twin);
``derivatives`` prints QE's finite-difference check of its own analytic D3
force and stress. Offline only: this never runs QE and never evaluates a
dispersion expression.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

# Ry/Bohr^3 -> eV/Angstrom^3 (CODATA 2018 Rydberg and Bohr radius).
RY_BOHR3_TO_EV_ANG3 = 13.605693122994 / 0.529177210903**3
# PW acceptance tolerances: energy Ha, every force component Ha/Bohr, every
# stress component eV/Angstrom^3.
LIMITS = {"energy": 1e-5, "forces": 1e-4, "stress": 2e-3}
# A dispersion correction (case minus its uncorrected or two-body twin) must
# match QE's to these limits, and must change the energy unless QE printed a
# D2 correction of exactly zero (no pair within the cutoff).
CORRECTION_LIMITS = {"energy": 1e-7, "forces": 1e-6, "stress": 2e-5}
MINIMUM_CORRECTION_HA = 1e-9
PSEUDOPOTENTIALS = ("tests/data/pw/O_ONCV_PBE-1.2.upf",
                    "regressions/pw/pbe-family/qe-inputs/h3-uks-rpbe/H_GTH_PBE_q1.gth",
                    "regressions/pw/pbe-family/qe-inputs/si2-rks-pbesol/Si_GTH_PBE_q4.gth",
                    "regressions/pw/d2-dispersion/C_GTH_PBE_q4.gth")


def number(token):
    value = float(token.upper().replace("D", "E"))
    if not math.isfinite(value):
        raise ValueError("nonfinite QE observable")
    return value


def parse(text, count):
    """Energy [Ha], forces [Ha/Bohr] and stress [eV/A^3] of one QE run."""
    lines = text.splitlines()
    evidence = {}

    def require(pattern):
        matches = [index for index, line in enumerate(lines) if re.search(pattern, line)]
        if len(matches) != 1:
            raise ValueError(f"expected one QE record: {pattern}")
        evidence[matches[0] + 1] = lines[matches[0]]
        return matches[0]

    require(r"Program PWSCF\s+v\.\s*7\.6\s")
    require(r"convergence has been achieved")
    require(r"JOB DONE\.")
    index = require(r"^!\s+total energy\s*=")
    energy = number(re.search(r"=\s*(\S+)\s+Ry", lines[index])[1]) / 2
    start = require(r"Forces acting on atoms \(cartesian axes, Ry/au\):")
    forces, row = [], start + 1
    while len(forces) < 3 * count:
        line = lines[row].strip()
        row += 1
        if not line:
            continue
        match = re.fullmatch(r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*(\S+)\s+(\S+)\s+(\S+)", line)
        if not match or int(match[1]) != len(forces) // 3 + 1:
            raise ValueError("invalid or unordered QE force row")
        forces.extend(number(value) / 2 for value in match.groups()[1:])
        evidence[row] = lines[row - 1]
    start = require(r"total\s+stress\s+\(Ry/bohr\*\*3\)")
    tensor = []
    for index in range(start + 1, start + 4):
        tensor.append([number(token) for token in lines[index].split()[:3]])
        evidence[index + 1] = lines[index]
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    pin = {"energy": energy, "forces": forces,
           "stress": [tensor[a][b] * RY_BOHR3_TO_EV_ANG3 for a, b in pairs]}
    # QE prints the D2 (london) correction once, in the final energy summary.
    d2 = [index for index, line in enumerate(lines)
          if re.match(r"\s*Dispersion Correction\s*=", line)]
    if len(d2) > 1:
        raise ValueError("expected at most one D2 Dispersion Correction line")
    if d2:
        evidence[d2[0] + 1] = lines[d2[0]]
        pin["dispersion_ry"] = number(re.search(r"=\s*(\S+)\s+Ry", lines[d2[0]])[1])
    return {"lines": dict(sorted(evidence.items())), **pin}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def capture(args):
    root = Path(__file__).resolve().parents[2]
    decks = [deck for folder in args.decks for deck in sorted(folder.glob("*.in"))]
    with args.output.open("w") as output:
        for deck in decks:
            text = deck.read_text()
            count = int(re.search(r"nat=(\d+)", text)[1])
            out = deck.with_suffix(".out")
            pin = {"case": deck.stem, "set": deck.parent.name, "version": "7.6",
                   "command": args.command, **parse(out.read_text(), count)}
            pin["sha256"] = {deck.name: digest(deck), out.name: digest(out)}
            for path in PSEUDOPOTENTIALS:
                if Path(path).name in text:
                    pin["sha256"][Path(path).name] = digest(root / path)
            output.write(json.dumps(pin, allow_nan=False) + "\n")


def load(path):
    return {record["case"]: record for record in map(json.loads, Path(path).read_text().splitlines())}


def maxima(native, reference):
    worst = {}
    for key in LIMITS:
        actual, target = native[key], reference[key]
        actual, target = ([actual], [target]) if key == "energy" else (actual, target)
        if len(actual) != len(target):
            raise ValueError(f"{key}: {len(actual)} components, pin has {len(target)}")
        residual = [a - b for a, b in zip(actual, target)]
        if not all(map(math.isfinite, residual)):
            raise ValueError(f"nonfinite {key} residual")
        worst[key] = max(map(abs, residual))
    return worst


def difference(record, base):
    return {key: ([a - b for a, b in zip(record[key], base[key])] if key != "energy"
                  else record[key] - base[key]) for key in LIMITS}


def bases(name):
    """The uncorrected twin and, for ATM cases, the two-body twin."""
    stem = name.split("-")[0]
    if name.endswith("-off"):
        return []
    twins = [stem + "-off"]
    if name.endswith("-atm"):
        twins.append(name.removesuffix("-atm"))
    return twins


def compare(native, pins):
    """Totals and dispersion corrections of native records against the QE pins."""
    report, passed = [], True
    for name, record in sorted(native.items()):
        total = maxima(record, pins[name])
        ok = all(total[key] <= LIMITS[key] for key in LIMITS)
        corrections = {}
        for twin in bases(name):
            if twin not in native or twin not in pins:
                continue
            delta = maxima(difference(record, native[twin]), difference(pins[name], pins[twin]))
            changed = (abs(pins[name]["energy"] - pins[twin]["energy"]) > MINIMUM_CORRECTION_HA
                       or pins[name].get("dispersion_ry") == 0)
            corrections[twin] = delta
            ok &= changed and all(delta[key] <= CORRECTION_LIMITS[key] for key in LIMITS)
        report.append({"case": name, "passed": ok, "total": total, "corrections": corrections})
        passed &= ok
    return report, passed


def check(args):
    native = {}
    for path in args.native:
        native.update(load(path))
    report, passed = compare(native, load(args.pins))
    for line in report:
        print(json.dumps(line, allow_nan=False))
    worst = {key: max(line["total"][key] for line in report) for key in LIMITS}
    print(json.dumps({"cases": len(report), "max_total": worst, "passed": passed}))
    raise SystemExit(not passed)


def derivatives(args):
    """QE central differences of the D3 correction vs QE's analytic one.

    xp/xm move the first H of `dense` by +-0.001 A in x; sp/sm shear
    x -> x +- 0.001 y (positions and cell). The uncorrected energy is
    subtracted before differencing, so only the D3 term is differenced.
    """
    pins = load(args.pins)
    e = {name: pins[name]["energy"] for name in pins}
    h_bohr = 0.001 / 0.529177210903
    fx = -((e["xp-bj-atm"] - e["xp-off"]) - (e["xm-bj-atm"] - e["xm-off"])) / (2 * h_bohr)
    analytic_fx = pins["dense-bj-atm"]["forces"][0] - pins["dense-off"]["forces"][0]
    # sigma_xy = -(1/V) dE/d(eps_xy); V of the dense cell in A^3.
    volume = 3.4 * 3.2 * 3.1
    hartree_ev = 27.211386245988
    sxy = -((e["sp-bj-atm"] - e["sp-off"]) - (e["sm-bj-atm"] - e["sm-off"])) / 0.002 * hartree_ev / volume
    analytic_sxy = pins["dense-bj-atm"]["stress"][3] - pins["dense-off"]["stress"][3]
    print(json.dumps({"fx_fd_ha_bohr": fx, "fx_analytic_ha_bohr": analytic_fx,
                      "sxy_fd_ev_a3": sxy, "sxy_analytic_ev_a3": analytic_sxy}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    pin = commands.add_parser("capture", help="parse <case>.out files into pins")
    pin.add_argument("--decks", type=Path, nargs="+", required=True,
                     help="qe/ and derivatives/")
    pin.add_argument("--command", required=True, help="the exact pw.x invocation")
    pin.add_argument("--output", type=Path, required=True)
    pin.set_defaults(run=capture)
    gate = commands.add_parser("check", help="compare native records to the pins")
    gate.add_argument("pins", type=Path)
    gate.add_argument("native", type=Path, nargs="+")
    gate.set_defaults(run=check)
    fd = commands.add_parser("derivatives", help="QE finite-difference check of its D3")
    fd.add_argument("pins", type=Path)
    fd.set_defaults(run=derivatives)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
