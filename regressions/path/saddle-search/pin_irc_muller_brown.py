"""Evaluate the published surface at fixed landmarks without following a path."""

import json
import platform
import sys
from pathlib import Path

chain = Path(__file__).resolve().parents[1] / "chain-of-states"
sys.path.insert(0, str(chain))
from pin_string_muller_brown import surface  # noqa: E402

if __name__ == "__main__":
    deck = json.loads(Path(sys.argv[1]).read_text())
    source = json.loads((chain / "string_muller_brown.json").read_text())
    coefficients = source["coefficients"]
    x, y, z = deck["saddle"]
    kick = deck["controls"]["kick"]
    points = dict(
        saddle=deck["saddle"],
        forward=[x, y + kick, z],
        backward=[x, y - kick, z],
        **deck["minima"],
    )
    print(
        json.dumps(
            dict(
                formula="Muller-Brown-1979-v1",
                python=platform.python_version(),
                units="dimensionless",
                mass=1,
                coefficients=coefficients,
                tolerances=source["tolerances"],
                **deck,
                landmarks={
                    name: dict(position=p, values=surface(coefficients, *p))
                    for name, p in points.items()
                },
            ),
            allow_nan=False,
        )
    )
