"""Print single-rank LAMMPS radial references as JSON lines."""

import json
from pathlib import Path

from lammps import lammps

INPUT = Path(__file__).parent / "inputs" / "radial"
DIMER = (INPUT / "in.dimer").read_text()
WCA = "1.122462048309373"
HARD = {
    "wca": (f"lj/cut {WCA}", "1 1"),
    "yukawa": ("yukawa 0.8 3", "2"),
    "buck": ("buck 3", "100 0.25 1"),
    "morse": ("morse 3", "1.5 2 1.1"),
}
OBLIQUE = "4.75 4.5 4.25"


def run(sim, interaction, end=OBLIQUE, units="lj", origin=4, *, deck=DIMER):
    sim.commands_string(
        deck.format(units=units, origin=origin, end=end, interaction=interaction)
    )
    return observables(sim)


def observables(sim):
    forces = list(sim.gather_atoms("f", 1, 3))
    pressure = sim.extract_compute("pv", 0, 1)
    scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
    return [sim.get_thermo("pe"), *forces, *(pressure[i] * scale for i in range(6))]


def soft(style, power, coupling, r6, charges):
    # PairLepton differentiates the same expression in both decks.
    if style == "lj-soft":
        potential = "4*(1/(s*s)-1/s-1/3^12+1/3^6)"
    else:
        potential = f"14.399645478487878*({charges})*(s^(-1/6)-1/3)"
    s = r6 if coupling == 1 else f"{r6}+0.5*(1-({coupling}))^{power}"
    return (
        "pair_style lepton 3\npair_modify shift no\n"
        f'pair_coeff * * "({coupling})*{potential};'
        f's={s}"'
    )


def pins(sim):
    for name, (style, coeff) in HARD.items():
        deck = f"pair_style {style}\npair_coeff * * {coeff}\npair_modify shift yes"
        yield name, run(sim, deck)
        yield name + "-image", run(sim, deck, "0.5 4.5 4.25", origin=11.75)
        cutoff = WCA if name == "wca" else "3"
        yield name + "-cut", run(sim, deck, cutoff + " 4 4", origin=0)
        yield name + "-out", run(sim, deck, "7.125 4 4")
        if name == "wca":
            yield "fene-wca", run(sim, (INPUT / "in.fene").read_text() + deck)

    for style, units, charges in [
        ("lj-soft", "lj", "1"),
        ("coul-soft", "metal", "1*(-1)"),
        ("coul-soft", "metal", "0.75*(-0.5)"),
        ("coul-soft", "metal", "0*(-0.5)"),
    ]:
        for power in (1, 2):
            for lam in (0, 0.25, 0.5, 0.75, 1):
                physical = soft(style, power, lam, "r^6", charges)
                values = run(sim, physical, units=units)
                # Auxiliary x separation = 1 + lambda. Atom 1 feels +dU/dlambda.
                auxiliary = soft(style, power, "r-1", "(0.875)^3", charges)
                derivative = run(sim, auxiliary, f"{5 + lam} 4 4", units)[1]
                key = f"{style}/{charges}/p{power}/{lam}"
                yield key, [*values, derivative]
                if power == 1 and lam == 0.5:
                    for suffix, end in [("cut", "7 4 4"), ("out", "7.125 4 4")]:
                        yield f"{key}/{suffix}", run(sim, physical, end, units)


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722
        for key, values in pins(sim):
            print(json.dumps({key: values}, allow_nan=False))
