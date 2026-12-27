"""Replay the nine archived Γ PBE decks with atomiverse.pw and check QE deltas."""

import json
import re
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse.pw import D2, PW, GthPseudopotential, UpfPseudopotential
from tools.qe_oracle import pin_periodic_dispersion as oracle

HERE = Path(__file__).resolve().parent
CASES = {
    "water-off", "water-on", "water-scaled", "water-short", "water-long",
    "water-self", "water-below", "sic-off", "sic-on",
}
Z = {"H": 1, "O": 8, "Si": 14, "C": 6}


def replay(deck):
    """Read just the fields used by these fixtures, in QE species order."""
    text = deck.read_text()
    fields = dict(re.findall(r"(\w+(?:\(\d+\))?)=([\d.]+)", text))
    species, geometry = text.split("ATOMIC_SPECIES\n")[1].split("CELL_PARAMETERS angstrom\n")
    cell, sites = geometry.split("ATOMIC_POSITIONS angstrom\n")
    use_d2 = "vdw_corr='grimme-d2'" in text
    potentials = []
    elements = {}
    for i, line in enumerate(species.splitlines(), 1):
        symbol, _, filename = line.split()
        z = Z[symbol]
        if filename.endswith(".upf"):
            potentials.append(UpfPseudopotential(str(HERE.parents[2] / "tests/data/pw" / filename)))
        else:
            name = Path(filename).stem.removeprefix(f"{symbol}_").replace("_", "-")
            potentials.append(GthPseudopotential(z, name))
        if use_d2:
            elements[z] = (float(fields[f"london_c6({i})"]), float(fields[f"london_rvdw({i})"]))

    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    # QE lists one vector per row. Frame stores lattice vectors in columns.
    lattice = np.fromstring(cell, sep=" ").reshape(3, 3)
    frame.box = molpy.Box(molpy.core.Cell.matrix(lattice.T.tolist()))
    atoms = molpy.Block()
    rows = [line.split() for line in sites.split("K_POINTS gamma")[0].splitlines()]
    atoms.insert("atomic_number", np.array([Z[row[0]] for row in rows], dtype=np.uint32))
    for index, axis in enumerate("xyz", 1):
        atoms.insert(axis, np.array([row[index] for row in rows], dtype=float))
    frame["atoms"] = atoms

    model = None
    if elements:
        model = D2(scale=float(fields["london_s6"]), cutoff_bohr=float(fields["london_rcut"]),
                   elements=elements)
    pw = PW(potentials=potentials, ecut_ry=float(fields["ecutwfc"]), k_mesh=1,
            xc="PBE", dispersion=model)
    pw.fft_grid = tuple(int(fields[f"nr{i}"]) for i in range(1, 4))
    pw.mix_beta = float(fields["mixing_beta"])
    pw.tol = 1e-9
    pw.max_iter = int(fields["electron_maxstep"])
    forces = np.asarray(pw.forces(frame)).ravel() * (0.529177210903 / 27.211386245988)
    result = pw.last_result
    if not result.converged:
        raise RuntimeError(f"{deck.stem}: SCF failed after {result.iterations} iterations")
    return dict(case=deck.stem, energy=result.energy_ha, forces=forces.tolist(),
                stress=list(pw.stress(frame)), iterations=result.iterations)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python.py OUTPUT.jsonl")
    decks = sorted((HERE / "qe").glob("*.in"))
    pins = oracle.load(HERE / "pins.jsonl")
    if {deck.stem for deck in decks} != CASES or pins.keys() != CASES:
        raise ValueError("expected the nine D2 decks and their QE pins")
    with Path(sys.argv[1]).open("w") as output:
        for deck in decks:
            print(json.dumps(replay(deck), allow_nan=False), file=output, flush=True)

    records = oracle.load(sys.argv[1])
    report, passed = oracle.compare(records, pins)
    if not passed or sum(len(row["corrections"]) for row in report) != 7:
        raise ValueError(f"QE 7.6 total or correction mismatch: {report}")
    off = records["water-off"]
    if any(oracle.maxima(records["water-below"], off).values()):
        raise ValueError("water-below must have zero correction")
    delta = oracle.maxima(records["water-self"], off)
    if not delta["energy"] or not delta["stress"] or delta["forces"]:
        raise ValueError("self images must change only energy and stress")
