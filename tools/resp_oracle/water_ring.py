"""Write a ring of hydrogen-bonded waters with a frozen-monomer PySCF ESP."""

import argparse
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from tools.pin_charges_oracle import BOHR, BONDI, MK_SCALES, esp_at, mk_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    count = 192
    radius = 1.5 / np.sin(np.pi / count)
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.9572, 0.0], [0.9266, -0.24, 0.0]])
    mol = gto.M(atom=list(zip("OHH", xyz)), basis="sto-3g", verbose=0)
    method = scf.RHF(mol).run()
    if not method.converged:
        raise RuntimeError("water RHF did not converge")
    dm = method.make_rdm1()
    angles = np.arange(count) * (2 * np.pi / count)
    rotations = [
        np.array(
            [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
        )
        for a in angles
    ]
    centers = [radius * r[:, 0] for r in rotations]
    sites = np.vstack([xyz @ r.T + c for r, c in zip(rotations, centers)])
    # Clip the monomer shells against adjacent waters.
    # A third neighbour is over 8.9 Å away, beyond any pair of shell radii.
    grid = mk_grid(xyz, [8, 1, 1])
    for i in (-2, -1, 1, 2):
        for p, z in zip(xyz @ rotations[i].T + centers[i] - centers[0], [8, 1, 1]):
            # Keep the outer envelope of the cluster.
            grid = grid[np.linalg.norm(grid - p, axis=1) >= max(MK_SCALES) * BONDI[z]]
    probes = np.vstack([grid @ r.T + c for r, c in zip(rotations, centers)])
    v = sum(esp_at(mol, dm, (probes - c) @ r) for r, c in zip(rotations, centers))
    with (args.directory / "ring.esp").open("w") as f:
        print(f"{len(sites):5d}{len(probes):5d}", file=f)
        np.savetxt(f, sites * BOHR, fmt=" " * 16 + "%16.7E" * 3)
        np.savetxt(f, np.column_stack((v, probes * BOHR)), fmt="%16.7E" * 4)
    with (args.directory / "ring.in").open("w") as f:
        print(
            "ring\n &cntrl\n nmol=1, iqopt=1, irstrnt=1, ihfree=1, qwt=0.0005,\n &end\n 1.0\nring",
            file=f,
        )
        print(f"{0:5d}{len(sites):5d}", file=f)
        for z in [8, 1, 1] * count + [0, 0]:
            print(f"{z:5d}{0:5d}", file=f)


if __name__ == "__main__":
    main()
