"""Archive restricted molecular DFTB+ thermodynamics and gradients."""

import argparse
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .pin_dftb2_k import BOHR, digest, tagged
else:
    from pin_dftb2_k import BOHR, digest, tagged

DECK = Path(__file__).parent / "inputs/dftbplus/fermi/molecule.hsd"
SHELL = {"H": "s", "C": "p", "O": "p"}
CASES = [
    ("mio", 0.01, ["H", "H"], [[0, 0, 0], [2.1, 0, 0]]),
    ("threeob", 0.03, ["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0.08]]),
    (
        "mio",
        0.01,
        ["C", "C", "H", "H", "H", "H"],
        [
            [-0.67, 0, 0],
            [0.67, 0, 0],
            [-1.21, 0.94, 0],
            [-1.21, -0.94, 0],
            [1.21, 0.94, 0],
            [1.21, -0.94, 0],
        ],
    ),
    ("mio", 0.0, ["H", "H"], [[0, 0, 0], [0.78, 0, 0]]),
]


def input_deck(directory, width, symbols, xyz):
    types = sorted(set(symbols))
    geometry = [
        str(types.index(sym) + 1) + " " + " ".join(str(x / BOHR) for x in r)
        for sym, r in zip(symbols, xyz, strict=True)
    ]
    deck = (
        DECK.read_text().replace("SK_DIR", str(directory)).replace("WIDTH", str(width))
    )
    angular = "\n".join(f'    {t} = "{SHELL[t]}"' for t in types)
    deck = deck.replace("ANGULAR", angular)
    return deck.replace("TYPES", " ".join(json.dumps(t) for t in types)).replace(
        "COORDS", "\n".join(geometry)
    )


def solve(args, sk, width, symbols, xyz):
    directory = getattr(args, sk + "_dir").resolve()
    types = sorted(set(symbols))
    files = [directory / f"{a}-{b}.skf" for a in types for b in types]
    n = len(symbols)
    m = sum(4 if SHELL[t] == "p" else 1 for t in symbols)
    with TemporaryDirectory(dir=args.scratch) as tmp:
        work = Path(tmp)
        deck = input_deck(directory, width, symbols, xyz)
        (work / "dftb_in.hsd").write_text(deck)
        out = subprocess.check_output([args.executable.resolve()], cwd=work, text=True)
        details = (work / "detailed.out").read_text()
        if "DFTB+ release 26.1 " not in out or "SCC converged" not in details:
            raise ValueError(out)
        tag = (work / "results.tag").read_text()

    def energy(label):
        field = details.split("\n" + label + ":")[1].split()[0]
        if len(field.partition(".")[2]) < 10 or not math.isfinite(float(field)):
            raise ValueError(field)
        return float(field)

    u = energy("Total energy")
    ts = energy("TS")
    (f,) = tagged(tag, "mermin_energy", ())
    if abs(f - energy("Total Mermin free energy")) > 1e-10 or abs(u - f - ts) > 2e-10:
        raise ValueError(details)
    return dict(
        program="DFTB+ 26.1",
        sk=sk,
        width=width,
        symbols=symbols,
        xyz=xyz,
        scc_tol=1e-12,
        sha256={p.name: digest(p) for p in [DECK, *files]},
        U=u,
        F=f,
        TS=ts,
        entropy=ts / width if width else 0,
        occupations=tagged(tag, "filling", (m, 1, 1)),
        electrons=tagged(tag, "number_of_electrons", (1,))[0],
        charges=tagged(tag, "gross_atomic_charges", (n,)),
        forces=tagged(tag, "forces", (3, n)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mio-dir", "threeob-dir", "scratch", "executable", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    rows = [solve(args, *case) for case in CASES]
    args.output.write_text("".join(json.dumps(row) + "\n" for row in rows))
