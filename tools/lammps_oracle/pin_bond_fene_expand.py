"""Single-rank expanded FENE dimer pins in LJ units."""

import json

from lammps import lammps
from pin_radial import INPUT, WCA, observables, run

interaction = (INPUT / "in.fene-expand").read_text()
cut = float(WCA)
cases = [
    ("ordinary", 4, (5, 4, 4), 0),
    ("zero", 4, (5, 4, 4), 0),
    ("oblique", 4, (5, 4.5, 4.25), 0.2),
    ("negative-offset", 4, (4.75, 4, 4), -0.25),
    ("periodic", 0.5, (11.25, 4, 4), 0.25),
    ("negative-s", 4, (4.5, 4, 4), 1.5),
    ("below", 0, (cut - 1e-5, 4, 4), 0),
    ("at", 0, (cut, 4, 4), 0),
    ("above", 0, (cut + 1e-5, 4, 4), 0),
    ("clamp", 4, (5.75, 4, 4), 0.25),
    ("fatal", 4, (7.25, 4, 4), 0.25),
]

sim = lammps(cmdargs=["-log", "none", "-screen", "none"])
assert sim.version() == 20250722 and sim.has_style("bond", "fene/expand")
for name, origin, end, delta in cases:
    style = "fene" if name == "ordinary" else "fene/expand"
    for epsilon in (0, 1):
        record = dict(
            lammps=sim.version(),
            case=name,
            origin=origin,
            end=end,
            delta=delta,
            epsilon=epsilon,
        )
        deck = interaction.format(
            style=style, epsilon=epsilon, offset="" if style == "fene" else delta
        )
        try:
            record["values"] = run(sim, deck, " ".join(map(str, end)), origin=origin)
        except Exception as exc:
            if name != "fatal" or "Bad FENE" not in str(exc):
                raise
            record["error"] = str(exc).splitlines()[0]
        else:
            assert name != "fatal"
        print(json.dumps(record, allow_nan=False))
sim.commands_string((INPUT / "in.fene-expand-types").read_text())
print(
    json.dumps(
        dict(lammps=sim.version(), case="two-types", values=observables(sim)),
        allow_nan=False,
    )
)
sim.close()
