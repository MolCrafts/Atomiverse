"""Print neutral conducting-cell references at two independent Ewald splits."""

import json

from lammps import lammps
from pin_ewald import DECK


def pin(sites, scale, alpha, cutoff, k, steps=0):
    lengths = [10, 11, 12]
    charges = [1, -0.75, 0.625, -0.875]
    atoms = "\n".join(
        f"create_atoms 1 single {x} {y} {z} units box\nset atom {i} charge {q}"
        for i, ((x, y, z), q) in enumerate(zip(sites, charges, strict=True), 1)
    )
    deck = DECK.replace("atom_style charge", "atom_style full").replace(
        "create_box 1 box",
        "create_box 1 box bond/types 1 extra/bond/per/atom 1 extra/special/per/atom 1",
    )
    atoms += (
        f"\nbond_style zero\nbond_coeff 1\nspecial_bonds coul {scale} 1 1"
        "\ncreate_bonds single/bond 1 1 2"
    )
    if steps:
        deck = deck.replace(
            "run 0",
            "group moving id 1\nvelocity moving set 1.5 0 0 units box\n"
            f"fix integrate all nve\ntimestep 0.01\nthermo 1\nrun {steps}",
        )
    with lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
        version = sim.version()
        if version != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires LAMMPS 20250722 on one rank")
        sim.commands_string(
            deck.format(
                region="block 0 10 0 11 0 12",
                atoms=atoms,
                cutoff=cutoff,
                alpha=alpha,
                k=k,
                bits=0,
            )
        )
        pressure = sim.extract_compute("total", 0, 1)
        factor = sim.get_thermo("vol") / sim.extract_global("nktv2p")
        return dict(
            version=version,
            steps=steps,
            final_sites=list(sim.gather_atoms("x", 1, 3)),
            lengths=lengths,
            sites=sites,
            charges=charges,
            scale=scale,
            alpha=alpha,
            cutoff=cutoff,
            k=k,
            energy=sim.get_thermo("pe"),
            forces=list(sim.gather_atoms("f", 1, 3)),
            virial=[pressure[i] * factor for i in range(6)],
        )


if __name__ == "__main__":
    for x in (9.99, 0.01):
        sites = [[x, 2, 3], [3.8, 3, 4], [7, 8, 5], [3, 9, 10]]
        for scale in (1, 0, 0.375):
            for split in ((1.25, 5.5, 34), (1.4, 6, 40)):
                print(json.dumps(pin(sites, scale, *split), allow_nan=False))
                if x == 9.99 and scale == 1:
                    for steps in (1, 2):
                        print(json.dumps(pin(sites, scale, *split, steps), allow_nan=False))
