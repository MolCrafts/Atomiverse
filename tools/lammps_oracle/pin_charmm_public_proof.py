"""Print isolated, single-rank LAMMPS references in metal units as JSON lines."""

import json
from pathlib import Path

from lammps import lammps

INPUT = Path(__file__).parent / "inputs" / "charmm_public_proof"
SINGLE = (INPUT / "in.single").read_text()
R4 = (INPUT / "in.r4").read_text()
OBLIQUE = [(4, 4, 4), (4.75, 4.5, 4.25), (5.3, 4.2, 5.4), (6.4, 5.5, 5.8)]
RIGHT = [(4, 4, 4), (5, 4, 4), (5, 5, 4), (5, 5, 5)]


def fields(values):
    return " ".join(map(str, values))


def run(sim, name, positions, params, interaction, *, types=None, side=40, deck=SINGLE):
    if types is None:
        types = [1] * len(positions)
    atoms = "\n".join(
        f"create_atoms {t} single {fields(pos)}"
        for t, pos in zip(types, positions, strict=True)
    )
    sim.commands_string(
        deck.format(
            side=side, ntypes=max(types), atoms=atoms, interaction=interaction
        )
    )
    # gather_atoms returns xyz triples in increasing tag order.
    forces = list(sim.gather_atoms("f", 1, 3))
    pressure = sim.extract_compute("pv", 0, 1)
    scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
    return {
        "id": name,
        "units": "metal",
        "version": sim.version(),
        "style": name.split("-")[0],
        "tags": list(sim.gather_atoms("id", 0, 1)),
        "types": types,
        "positions": positions,
        "side": side,
        "params": params,
        "energy": sim.get_thermo("pe"),
        "forces": [forces[i : i + 3] for i in range(0, len(forces), 3)],
        "virial": [pressure[i] * scale for i in range(6)],
    }


def bonded(sim, name, kind, positions, params):
    style = name.split("-")[0]
    tags = fields(range(1, len(positions) + 1))
    interaction = (
        "pair_style zero 8\npair_coeff * *\n"
        f"{kind}_style {style}\n{kind}_coeff 1 {fields(params)}\n"
        f"create_bonds single/{kind} 1 {tags}"
    )
    return run(sim, name, positions, params, interaction)


def pins(sim):
    reflected = [(x, y, 8 - z) for x, y, z in OBLIQUE]
    for name, xyz in [("oblique", OBLIQUE), ("reflected", reflected)]:
        yield bonded(sim, f"charmm-{name}", "dihedral", xyz, [1.5, 3, 37, 0])
    for name, xyz in [("oblique", OBLIQUE), ("right", RIGHT)]:
        for i in range(4):
            amps = [int(j == i) for j in range(4)]
            yield bonded(sim, f"opls-{name}-k{i + 1}", "dihedral", xyz, amps)
        yield bonded(sim, f"opls-{name}-mixed", "dihedral", xyz, [1, -2, -3, 4])

    yield bonded(
        sim, "fene-oblique", "bond", OBLIQUE[:2], [0.77555999358000005, 1.5, 0, 1]
    )
    for name, end in [("acute", (4.4, 5.1, 3.6)), ("obtuse", (5.9, 4.3, 5.3))]:
        yield bonded(
            sim, f"cosine-{name}", "angle", [*OBLIQUE[:2], end], [0.051703999572000003]
        )

    strength, sigma, rc = 4 * 0.025851999786000002, 0.775, 1.9375
    cases = [
        ("oblique", OBLIQUE[:2], [1, 1], [1, 1, 1], 0),
        ("near", [(4, 4, 4), (5.9, 4, 4)], [1, 1], [1, 1, 1], 0),
        ("cut", [(4, 4, 4), (4 + rc, 4, 4)], [1, 1], [1, 1, 1], 0),
        ("out", [(4, 4, 4), (6, 4, 4)], [1, 1], [1, 1, 1], 0),
        ("non-target", OBLIQUE[:2], [1, 2], [1, 1, 1], 0),
    ]
    # Only the chain endpoints interact. Keep the other two shell weights distinct.
    for n in (2, 3, 4):
        xyz = [OBLIQUE[0], *OBLIQUE[2:n], OBLIQUE[1]]
        for name, value in [("excluded", 0), ("fractional", 0.375), ("full", 1)]:
            weights = [0.25, 0.5, 0.75]
            weights[n - 2] = value
            cases.append(
                (f"1{n}-{name}", xyz, [1] + [2] * (n - 2) + [1], weights, n - 1)
            )
    for name, xyz, types, weights, bond_count in cases:
        bonds = "\n".join(
            f"create_bonds single/bond 1 {i} {i + 1}" for i in range(1, bond_count + 1)
        )
        interaction = R4.format(
            strength=strength, sigma=sigma, rc=rc, weights=fields(weights), bonds=bonds
        )
        yield run(
            sim,
            f"r4-{name}",
            xyz,
            [strength, sigma, rc, *weights, bond_count],
            interaction,
            types=types,
        )

    coeffs = [(1000, 3, 1, 50, 20), (700, 2.5, 1.2, 30, 10), (500, 2, 1.1, 40, 5)]
    for name, xyz, types in [
        ("dimer", [(4, 4, 4), (6.5, 4, 4)], [1, 1]),
        ("oblique", [(4, 4, 4), (6, 5, 5.25)], [1, 1]),
        (
            "typed",
            [(4, 4, 4), (6, 5, 5.25), (5, 7, 4), (8, 6, 4), (7, 4, 7)],
            [1, 2, 1, 2, 1],
        ),
    ]:
        pairs = [(1, 1)] if max(types) == 1 else [(1, 1), (1, 2), (2, 2)]
        rows = coeffs[: len(pairs)]
        table = "\n".join(
            f"pair_coeff {i} {j} {fields(row)}"
            for (i, j), row in zip(pairs, rows, strict=True)
        )
        for side in (40, 50):
            for mode, shift, tail in [("raw", 0, 0), ("shift", 1, 0), ("tail", 0, 1)]:
                interaction = (
                    f"pair_style born 8\n{table}\npair_modify shift {shift} tail {tail}"
                )
                params = [
                    8,
                    shift,
                    tail,
                    *(v for row in rows for v in row),
                ]
                yield run(
                    sim,
                    f"born-{name}-{side}-{mode}",
                    xyz,
                    params,
                    interaction,
                    types=types,
                    side=side,
                )


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {sim.version()}")
        if sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use exactly one MPI rank")
        for kind, style in [
            ("dihedral", "charmm"),
            ("dihedral", "opls"),
            ("bond", "fene"),
            ("angle", "cosine"),
            ("pair", "lepton"),
            ("pair", "born"),
        ]:
            if not sim.has_style(kind, style):
                raise RuntimeError(f"Missing LAMMPS {kind}_style {style}")
        seen = set()
        for record in pins(sim):
            if record["id"] in seen:
                raise ValueError(f"Duplicate case {record['id']}")
            seen.add(record["id"])
            print(json.dumps(record, allow_nan=False))

        # A rejected input has no numerical reference. Run it last because
        # LAMMPS may leave the simulation unusable after an input error.
        try:
            run(
                sim,
                "born-conflict",
                [(4, 4, 4), (6.5, 4, 4)],
                [8, 1, 1, 1000, 3, 1, 50, 20],
                "pair_style born 8\npair_coeff 1 1 1000 3 1 50 20\npair_modify shift yes tail yes",
            )
        except Exception as exc:
            if "Cannot have both pair_modify shift and tail set to yes" not in str(exc):
                raise
        else:
            raise RuntimeError("LAMMPS accepted simultaneous Born shift and tail")
