"""Replay the four displaced Si2 decks through public Python PW."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import molpy
import numpy as np
from atomiverse.pw import PW, UpfPseudopotential

from tools.qe_oracle import pin_nlcc
from tools.qe_oracle.pin_periodic_dispersion import digest

ROOT = Path(__file__).resolve().parent
CASES = {"rks-on", "rks-off", "uks-on", "uks-off"}
FRAME_RY_EV = 13.605693  # cpu/planewave/rounded_units.h, used for Frame publication


def complete(path):
    """Reject duplicates before the pin loader's case dictionary can hide them."""
    records = pin_nlcc.load(path)
    if records.keys() != CASES or len(path.read_text().splitlines()) != len(CASES):
        raise ValueError(f"{path}: expected exactly one record for each NLCC deck")
    for name, row in records.items():
        for key, shape in (
            ("energy", ()),
            ("smearing", ()),
            ("forces", (6,)),
            ("stress", (6,)),
        ):
            values = np.asarray(row[key])
            if (
                values.shape != shape
                or values.dtype.kind not in "fi"
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"{name}: invalid {key}")
        if name.startswith("uks") and row["smearing"] != 0:
            raise ValueError(f"{name}: fixed occupations must have zero entropy")
    return records


def evaluate(name, provider):
    deck = (ROOT / "qe" / f"{name}.in").read_text()
    cell, sites = deck.split("CELL_PARAMETERS angstrom\n")[1].split(
        "ATOMIC_POSITIONS angstrom\n"
    )
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    # QE writes one vector per row. Cell.matrix expects lattice columns.
    frame.box = molpy.Box(
        molpy.core.Cell.matrix(np.loadtxt(cell.splitlines()).T.tolist())
    )
    atoms = molpy.Block()
    xyz = np.loadtxt(sites.split("K_POINTS")[0].splitlines(), usecols=(1, 2, 3))
    for key, column in zip("xyz", xyz.T):
        atoms.insert(key, column.copy())
    atoms.insert("atomic_number", np.full(2, 14, dtype=np.uint32))
    atoms.insert("mass", np.full(2, 28.0855))
    frame["atoms"] = atoms

    method = PW(potentials=[provider], ecut_ry=12, k_mesh=1, xc="PBE")
    method.fft_grid = [48] * 3
    method.mix_beta = 0.25
    method.tol = 1e-9
    method.max_iter = 250
    if name.startswith("uks"):
        method.spin_polarized = True
        method.multiplicity = 3  # Eight electrons, five up and three down.
    else:
        method.smearing = "fermi_dirac"
        method.degauss = 0.02
        method.extra_bands = 3

    forces = method.forces(frame)
    result = method.last_result
    if not result.converged or forces.shape != (2, 3):
        raise ValueError(f"{name}: failed force evaluation")
    published = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    np.testing.assert_array_equal(published, forces)
    energy_ev = result.energy * FRAME_RY_EV
    np.testing.assert_allclose(frame.meta["energy"], energy_ev, rtol=1e-12)

    stress = method.stress(frame)
    final = method.last_result
    if not final.converged or stress.shape != (6,):
        raise ValueError(f"{name}: failed stress evaluation")
    np.testing.assert_allclose(
        frame.meta["stress"], stress * frame.box.volume(), rtol=1e-12
    )
    np.testing.assert_allclose(frame.meta["energy"], energy_ev, rtol=1e-12)
    return {
        "case": name,
        "iterations": [result.iterations, final.iterations],
        "converged": result.converged and final.converged,
        "energy": result.energy_ha,
        "smearing": result.e_entropy / 2,
        "forces": (forces.ravel() * (0.529177210903 / 27.211386245988)).tolist(),
        "stress": stress.tolist(),
    }


def check(path, pins):
    native = complete(path)
    for name, row in native.items():
        if row["converged"] is not True:
            raise ValueError(f"{name}: unconverged")
    report, _ = pin_nlcc.compare(native, pins)
    for line in report:
        if "core_effect" in line:
            spin = line["core_effect"]
            actual, oracle = (
                data[spin + "-on"]["smearing"] - data[spin + "-off"]["smearing"]
                for data in (native, pins)
            )
            residual = abs(actual - oracle)
            line["residual"]["smearing"] = residual
            line["oracle"]["smearing"] = abs(oracle)
            line["passed"] &= residual <= 2 * pin_nlcc.SMEARING_LIMIT
            if spin == "rks":
                line["passed"] &= abs(oracle) > pin_nlcc.SMEARING_LIMIT
        print(json.dumps(line, allow_nan=False))
    return len(report) == 6 and all(line["passed"] for line in report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--strip-all", action="store_true", help="negative control")
    args = parser.parse_args()
    pins = complete(ROOT / "pins.jsonl")
    source = ROOT / "Si.upf"
    for name, pin in pins.items():
        for file in (source, ROOT / "qe" / f"{name}.in", ROOT / "qe" / f"{name}.out"):
            if digest(file) != pin["sha256"][file.name]:
                raise ValueError(f"{file}: changed since QE capture")
    text, count = re.subn(
        r"<PP_NLCC\b.*?</PP_NLCC>\n", "", source.read_text(), flags=re.DOTALL
    )
    if count != 1 or text.count('core_correction="T"') != 1:
        raise ValueError("expected one declared XML core density")
    with TemporaryDirectory() as directory:
        off = Path(directory) / "Si-off.upf"
        off.write_text(text.replace('core_correction="T"', 'core_correction="F"'))
        stripped = UpfPseudopotential(str(off))
        core = stripped if args.strip_all else UpfPseudopotential(str(source))
        with args.output.open("w") as output:
            for name in sorted(pins):
                record = evaluate(name, stripped if name.endswith("-off") else core)
                print(json.dumps(record, allow_nan=False), file=output, flush=True)
    return not check(args.output, pins)


if __name__ == "__main__":
    raise SystemExit(main())
