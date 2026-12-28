"""Print versioned OpenMM energies and forces for each configuration and slot."""

import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
import openmm as mm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.openmm_oracle.rest2 import EV, context, measure


def pin(d, platform):
    for name, mask, bonds in d["cases"]:
        n = len(mask)
        ctx = context(d, mask, bonds, platform)
        results = {}
        for key in ("x", "y"):
            coords = np.array(d[key][:n], float)
            ctx.setPositions(coords / 10)
            results[key] = []
            for l in d["lambdas"]:
                e, f = measure(ctx, l)
                state = ctx.getState(parameterDerivatives=True)
                derivatives = state.getEnergyParameterDerivatives()
                results[key].append(
                    dict(
                        energy=e,
                        components=[
                            derivatives[k] / EV for k in ("solute", "mixed", "solvent")
                        ],
                        forces=f.tolist(),
                        groups=[measure(ctx, l, g)[0] for g in (1, 2)],
                    )
                )
        del ctx
        for i, j in [(0, 1), (1, 0)]:
            x, y = results["x"], results["y"]
            energies = [x[i]["energy"], y[j]["energy"], y[i]["energy"], x[j]["energy"]]
            delta = (sum(energies[2:]) - sum(energies[:2])) / (
                d["temperature"] * 1.380649e-23 / 1.602176634e-19
            )
            p = math.exp(min(0, -delta))
            yield dict(
                case=name,
                version=mm.version.full_version,
                revision=mm.version.git_revision,
                platform=platform,
                units="metal",
                tags=d["tags"][:n],
                temperature=d["temperature"],
                lambdas=d["lambdas"],
                slots=[i, j],
                groups=["nonbonded", "bond"],
                states=results,
                energies=energies,
                probability=p,
                draws=d["draws"],
                accept=[u < p for u in d["draws"]],
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--platform", default="Reference", choices=["Reference"])
    args = a.parse_args()
    with args.output.open("w") as out:
        for row in pin(json.loads(args.input.read_text()), args.platform):
            print(json.dumps(row), file=out)
            print(row["version"], row["case"], row["energies"], row["probability"])
