"""Print neutral periodic LAMMPS direct Ewald references in atom ID order."""

import json
from pathlib import Path

from lammps import lammps
from pin_screened_walk import gather

IONS = [
    [0.4, 3.1, 4.2],
    [11.6, 3.7, 4.4],
    [4.2, 7.5, 6.1],
    [6.3, 6.7, 5.8],
    [7.1, 8.6, 8.2],
    [8.4, 4.3, 7.3],
]
Q = [1, -0.75, 0.5, -1, -0.25, 0.5]
CASES = [
    ("ortho", [12, 13, 14], [0, 0, 0], IONS, Q),
    ("tilted", [12, 13, 14], [1.1, -1.4, 0.8], IONS, Q),
    ("dimer", [12] * 3, [0] * 3, [[4, 4, 4], [8.25, 7.125, 6.375]], [1, -1]),
]


def pin(name, lengths, tilts, xyz, charges, m):
    alpha, cutoff = 0.35, 3
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use single-rank LAMMPS 20250722")
        x, y, z = lengths
        xy, xz, yz = tilts
        shape = (
            f"prism 0 {x} 0 {y} 0 {z} {xy} {xz} {yz}"
            if any(tilts)
            else f"block 0 {x} 0 {y} 0 {z}"
        )
        sim.commands_string(f"""units lj
atom_style charge
atom_modify map array
region cell {shape} units box
create_box {len(charges)} cell
mass * 1
variable alpha equal {alpha}
variable m equal {m}
""")
        for i, ((x, y, z), q) in enumerate(zip(xyz, charges, strict=True), 1):
            sim.command(f"create_atoms {i} single {x} {y} {z} units box")
            sim.command(f"set type {i} charge {q}")
        # All image separations exceed 0.5. Only Lepton supplies real space.
        sim.command(f"pair_style hybrid/overlay coul/long 0.5 lepton {cutoff}")
        sim.command("pair_coeff * * coul/long")
        for i, qi in enumerate(charges, 1):
            for j, qj in enumerate(charges[i - 1 :], i):
                sim.command(
                    f'pair_coeff {i} {j} lepton "({qi})*({qj})*erfc({alpha}*r)/r"'
                )
        sim.file(str(Path(__file__).parent / "inputs/pme/in.pme"))
        return dict(
            case=name,
            version=sim.version(),
            lengths=lengths,
            tilts=tilts,
            xyz=xyz,
            charges=charges,
            alpha=alpha,
            cutoff=cutoff,
            kmax=[m] * 3,
            **gather(sim),
        )


if __name__ == "__main__":
    for case in CASES:
        for modes in (8, 12, 16):
            print(json.dumps(pin(*case, modes), allow_nan=False))
