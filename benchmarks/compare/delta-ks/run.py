"""Time the frozen-IMOM alpha promotion on conjugated C19H20O."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CASE = ROOT / "regressions/scf/uks/delta-ks"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=("cpu", "pyscf"))
    args = parser.parse_args()
    pin = json.loads((CASE / "chain.json").read_text())
    settings = dict(
        engine=args.engine,
        atoms=len(pin["numbers"]),
        basis=pin["basis"],
        hole=pin["hole"],
        particle=pin["particle"],
        xc="LSDA",
        grid_level=3,
        energy_tol_ha=1e-12,
        gradient_tol=1e-8,
        density_tol=None,
        max_cycles=200,
    )
    if args.engine == "cpu":
        import atomiverse

        solve = run_path(str(CASE / "replay.py"))["solve"]
        solve(pin, version=atomiverse.__version__, **settings)
        return

    promotion = run_path(str(ROOT / "tools/pyscf_oracle/pin_delta_ks.py"))["promotion"]
    row, seconds = promotion(
        pin["numbers"], pin["xyz"], pin["basis"], pin["hole"], pin["particle"]
    )
    check_reference(row, pin)
    print(
        json.dumps(
            dict(
                **settings,
                version=row["version"],
                seconds=seconds,
                ground=row["ground"],
                excited=row["excited"],
                iterations=row["iterations"],
                q=row["projections"],
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def check_reference(row, pin):
    """Reject drift from the archived root before reporting PySCF timing."""
    for key in ("ground", "excited", "gap"):
        np.testing.assert_allclose(row[key], pin[key], atol=1e-7, rtol=0)
    for key in ("projections", "s2"):
        np.testing.assert_allclose(row[key], pin[key], atol=1e-6, rtol=0)
    for key in ("masks", "counts"):
        np.testing.assert_array_equal(row[key], pin[key])


if __name__ == "__main__":
    main()
