"""The systems that the methods run on, and what a principle does to them."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import molpy
import numpy as np

MASS = {
    1: 1.008,
    2: 4.002602,
    5: 10.81,
    6: 12.011,
    8: 15.999,
    9: 18.998403163,
    11: 22.990,
    14: 28.085,
    15: 30.974,
    16: 32.06,
    17: 35.453,
    18: 39.948,
    26: 55.845,
    35: 79.904,
    53: 126.90447,
    79: 196.966569,
}


@dataclass(frozen=True)
class System:
    """Atoms in a cell. Lattice vectors are the columns of ``cell`` [Å]."""

    numbers: np.ndarray
    xyz: np.ndarray
    cell: np.ndarray | None = None  # None: an isolated molecule
    units: str = "electronic"
    types: np.ndarray | None = None  # force-field types; all zero by default
    columns: dict = field(default_factory=dict)  # further atom columns
    topology: dict = field(default_factory=dict)  # block name -> atom index table

    def frame(self) -> molpy.Frame:
        frame = molpy.Frame()
        frame.meta["units_style"] = self.units
        n = len(self.numbers)
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.asarray(self.numbers, dtype=np.uint32))
        atoms.insert("mass", np.array([MASS[z] for z in self.numbers]))
        atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
        atoms.insert(
            "type_id", np.zeros(n, dtype=np.uint64) if self.types is None else np.asarray(self.types, dtype=np.uint64)
        )
        for k, column in zip("xyz", self.xyz.T, strict=True):
            atoms.insert(k, column.copy())
            atoms.insert("v" + k, np.zeros(n))
        for name, column in self.columns.items():
            atoms.insert(name, np.array(column))
        frame["atoms"] = atoms
        for name, table in self.topology.items():
            block = molpy.Block()
            for key, column in zip("ijkl", np.transpose(table), strict=False):  # two to four atoms a row
                block.insert("atom" + key, column.astype(np.uint64))
            block.insert("type_id", np.ones(len(table), dtype=np.uint64))
            frame[name] = block
        cell = self.cell
        if cell is None:
            cell = np.eye(3) * (2 * np.ptp(self.xyz, axis=0).max() + 30)
        frame.box = molpy.Box(molpy.core.Cell.matrix(np.asarray(cell).tolist()))
        return frame

    @property
    def volume(self) -> float:
        return abs(np.linalg.det(self.cell))

    def moved(self, shift) -> System:
        return replace(self, xyz=self.xyz + shift)

    def rotated(self, rotation) -> System:
        return replace(self, xyz=self.xyz @ np.transpose(rotation))

    def strained(self, strain) -> System:
        """Apply (1 + strain), then turn the cell back to upper triangular form."""
        turn, cell = np.linalg.qr((np.eye(3) + strain) @ self.cell)
        sign = np.diag(np.sign(np.diag(cell)))
        turn, cell = turn @ sign, sign @ cell
        return replace(self, cell=cell, xyz=self.xyz @ (np.eye(3) + strain).T @ turn)

    def swapped(self, i: int, j: int) -> System:
        """Exchange two atoms in the order of the arrays, not in space."""
        order = np.arange(len(self.numbers))
        order[[i, j]] = j, i
        name = np.argsort(order)
        return replace(
            self,
            numbers=self.numbers[order],
            xyz=self.xyz[order],
            types=None if self.types is None else np.asarray(self.types)[order],
            columns={key: np.asarray(value)[order] for key, value in self.columns.items()},
            topology={key: name[np.asarray(table)] for key, table in self.topology.items()},
        )

    def doubled(self, shift) -> System:
        """Two copies, the second one moved by ``shift``."""
        n = len(self.numbers)
        return replace(
            self,
            numbers=np.tile(self.numbers, 2),
            xyz=np.vstack([self.xyz, self.xyz + shift]),
            types=None if self.types is None else np.tile(self.types, 2),
            columns={key: np.tile(value, 2) for key, value in self.columns.items()},
            topology={key: np.vstack([table, np.asarray(table) + n]) for key, table in self.topology.items()},
        )


def _jiggled(xyz, size, seed=1):
    """Off the lattice sites, where symmetry would hide a wrong force."""
    return xyz + np.random.default_rng(seed).uniform(-size, size, np.shape(xyz))


def _lattice(cells: int, basis) -> np.ndarray:
    corners = np.indices((cells,) * 3).reshape(3, -1).T
    return (corners[:, None, :] + np.asarray(basis)).reshape(-1, 3)


_FCC = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])


def argon(side: int = 6) -> System:
    """Liquid argon density, 0.02071 atoms/Å³ (Rahman, Phys. Rev. 136, A405 (1964))."""
    spacing = 0.02071 ** (-1 / 3)
    xyz = _lattice(side, [[0.5, 0.5, 0.5]]) * spacing
    return System(np.full(len(xyz), 18), _jiggled(xyz, 0.2), np.eye(3) * side * spacing, "metal")


def point_dipoles() -> System:
    """Three fixed, nonparallel moments [e Å] in a neutral periodic cell."""
    return System(
        np.full(3, 18),
        np.array([[0.31, 1.18, 3.20], [10.97, 2.04, 2.43], [1.07, 3.24, 4.33]]),
        np.eye(3) * 12,
        "metal",
        columns={
            "charge": [0.7, -0.4, -0.3],
            "mux": [0.37, -0.41, 0.13],
            "muy": [-0.23, 0.62, 0.29],
            "muz": [0.51, 0.17, -0.54],
        },
    )


def three_atoms() -> System:
    return System(np.full(3, 18), np.array([[4.1, 4.9, 5.2], [6.0, 5.1, 5.0], [7.8, 5.0, 4.8]]), np.eye(3) * 20, "lj")


def electrode_plates() -> System:
    """One carbon site per plate, with distinct types for the applied potentials."""
    return System(
        np.array([6, 6]),
        np.array([[6.0, 6.0, 18.0], [6.0, 6.0, 22.0]]),
        np.diag([12.0, 12.0, 40.0]),
        "metal",
        types=np.array([1, 2]),
        columns={"charge": np.zeros(2)},
    )


def argon_crystal() -> System:
    xyz = _lattice(4, _FCC) * 5.3
    return System(np.full(len(xyz), 18), xyz, np.eye(3) * 4 * 5.3, "metal")


def silicon() -> System:
    xyz = _lattice(2, np.vstack([_FCC, _FCC + 0.25])) * 5.431
    return System(np.full(len(xyz), 14), _jiggled(xyz, 0.1), np.eye(3) * 2 * 5.431, "metal")


def oxygen_cage() -> System:
    """A distorted Si cage with an oxygen near a periodic face, in Å."""
    xyz = np.array(
        [
            [0, 0, 0],
            [1.52, 0.1, -0.2],
            [-1.87, 0.08, 0.12],
            [0.15, 1.7, 0.21],
            [-0.3, -1.55, -0.12],
            [0.21, 0.15, 1.63],
            [-0.13, 0.18, -1.75],
        ]
    )
    return System(
        np.array([8] + [14] * 6),
        (xyz + np.array([0.5, 5, 5])) % 10,
        10 * np.eye(3),
        "metal",
        types=np.array([0] + [1] * 6),
    )


def salt() -> System:
    xyz = _lattice(2, np.vstack([_FCC, _FCC + np.array([0.5, 0, 0])])) * 5.64
    numbers = np.tile([11] * 4 + [17] * 4, 8)
    return System(
        numbers,
        _jiggled(xyz, 0.1),
        np.eye(3) * 2 * 5.64,
        "metal",
        columns={"charge": np.where(numbers == 11, 1.0, -1.0)},
    )


def sparse_salt() -> System:
    """One charged cation and anion per conventional cell."""
    crystal = salt()
    crystal.columns["charge"].reshape(-1, 4)[:, 1:] = 0
    return crystal


def salt_film() -> System:
    """Periodic in x and y, open in z."""
    film = salt()
    return replace(film.moved([0, 0, 9.0]), cell=np.diag([2 * 5.64, 2 * 5.64, 30.0]))


def chain() -> System:
    """Five beads with every bonded term away from its minimum."""
    xyz = np.array([[0, 0, 0], [1.5, 0.2, 0], [2.1, 1.6, 0.1], [3.6, 1.7, 0.6], [4.0, 3.0, 1.3]])
    topology = {
        "bonds": np.array([[0, 1], [1, 2], [2, 3], [3, 4]]),
        "angles": np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]]),
        "dihedrals": np.array([[0, 1, 2, 3], [1, 2, 3, 4]]),
    }
    return System(np.full(5, 6), xyz, units="metal", topology=topology)


def charged_chain() -> System:
    return replace(chain(), columns={"charge": np.array([0.3, -0.2, 0.1, -0.4, 0.2])})


def branched_chain() -> System:
    impropers = np.array([[0, 1, 2, 3], [4, 3, 2, 1]])
    return replace(chain(), topology={**chain().topology, "impropers": impropers})


def methanoate() -> System:
    return System(
        np.array([6, 8, 8, 1]),
        np.array([[0, 0, 0], [1.22, 0.08, 0.03], [-0.61, 1.12, -0.04], [-0.58, -0.94, 0.08]]),
    )


def bromoiodomethane_water() -> System:
    """CH2BrI with an off-axis water oxygen near iodine."""
    return System(
        np.array([6, 53, 35, 1, 1, 8, 1, 1]),
        np.array(
            [
                [0, 0, 0],
                [0.07, -0.05, 2.15],
                [1.83, 0.02, -0.66],
                [-0.52, 0.90, -0.33],
                [-0.49, -0.88, -0.40],
                [0.63, -0.12, 5.14],
                [1.34, 0.51, 5.34],
                [-0.07, 0.45, 5.49],
            ]
        ),
    )


def chlorofluoromethane_gfn1() -> System:
    """Distorted CH2FCl with off-axis C-Cl and C-F bonds."""
    return System(
        np.array([6, 17, 9, 1, 1]),
        np.array([[0, 0, 0], [0.07, -0.05, 1.82], [1.30, 0.05, -0.46], [-0.52, 0.90, -0.33], [-0.49, -0.88, -0.40]]),
    )


def chlorofluoromethane() -> System:
    """Distorted CH2FCl with off-axis C–F and C–Cl bonds."""
    return System(
        np.array([6, 17, 9, 1, 1]),
        np.array([[0, 0, 0], [0.08, -0.06, 1.83], [1.36, 0.09, -0.47], [-0.50, 0.91, -0.33], [-0.57, -0.84, -0.42]]),
    )


def bromoiodomethane() -> System:
    """Distorted CH2BrI with off-axis C–Br and C–I bonds."""
    return System(
        np.array([6, 35, 53, 1, 1]),
        np.array([[0, 0, 0], [0.08, -0.06, 1.94], [2.01, 0.09, -0.71], [-0.50, 0.91, -0.33], [-0.57, -0.84, -0.42]]),
    )


def silylborane_ipea() -> System:
    """Distorted H3Si-BH2 with a Si-B bond along z."""
    return System(
        np.array([14, 5, 1, 1, 1, 1, 1]),
        np.array(
            [
                [0, 0, 0],
                [0, 0, 2.03],
                [1.40, 0.03, -0.51],
                [-0.73, 1.18, -0.47],
                [-0.66, -1.23, -0.52],
                [0.1, 1.02, 2.65],
                [-0.06, -1.07, 2.61],
            ]
        ),
    )


def phosphine_sulfide() -> System:
    """Distorted H3PS with an off-axis P–S bond."""
    return System(
        np.array([15, 16, 1, 1, 1]),
        np.array([[0, 0, 0], [0.12, -0.08, 1.94], [1.31, 0.03, -0.53], [-0.62, 1.18, -0.44], [-0.71, -1.11, -0.48]]),
    )


def tilted_silylborane() -> System:
    """Distorted H2B-SiH3 with a tilted B-Si bond."""
    return System(
        np.array([5, 14, 1, 1, 1, 1, 1]),
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.95, 0.03, -0.05],
                [-0.63, 1.03, -0.02],
                [-0.56, -1.04, 0.06],
                [2.47, 1.36, 0.08],
                [2.40, -0.69, 1.18],
                [2.49, -0.72, -1.20],
            ]
        ),
    )


def water() -> System:
    """One molecule without symmetry, away from the minimum."""
    return System(np.array([8, 1, 1]), np.array([[0.05, 0.02, 0.11], [0.03, 0.80, -0.47], [-0.06, -0.72, -0.51]]))


def displaced_water_chain() -> System:
    """Eight parallel waters, with the second oxygen moved by +1e-4 Bohr along z."""
    xyz = np.array(
        [(4.0 * j, y, z) for j in range(8) for y, z in ((0.0, 0.1173), (0.7572, -0.4692), (-0.7572, -0.4692))]
    )
    xyz[3, 2] += 1e-4 / 1.8897261245650618
    return System(np.array([8, 1, 1] * 8), xyz)


def polar_water() -> System:
    return replace(
        water(), units="metal", types=np.array([0, 1, 1]), columns={"charge": np.array([-0.834, 0.417, 0.417])}
    )


def water_pair() -> System:
    return replace(water().doubled([2.6, 1.4, 1.9]), units="metal")


def water_trimer() -> System:
    """Three tagged waters across the x boundary, with distinct contact angles."""
    xyz = np.array(
        [
            [19.65, 7.0, 8.0],
            [0.6072, 7.0, 8.0],
            [19.41, 7.9266, 8.0],
            [2.5372, 7.37, 7.741],
            [2.5372, 7.37, 8.6982],
            [1.6106, 7.37, 7.501],
            [1.14, 9.43, 8.71],
            [1.14, 8.4728, 8.71],
            [1.14, 9.67, 7.7834],
        ]
    )
    return System(
        np.tile([8, 1, 1], 3),
        xyz,
        np.diag([20.0, 22.0, 24.0]),
        "metal",
        types=np.tile([0, 1, 1], 3),
        columns={"tag": np.arange(1, 10, dtype=np.int32)},
    )


def tip4p_pair() -> System:
    """The tags name the molecules: the hydrogens follow their oxygen."""
    waters = polar_water().doubled([2.6, 1.4, 1.9])
    return replace(waters, columns={**waters.columns, "tag": np.arange(1, 7, dtype=np.int32)})


def water_box() -> System:
    return replace(water().doubled([2.6, 1.4, 1.9]), cell=np.diag([6.0, 6.3, 6.6]))


def hydrogen(distance: float = 0.78) -> System:
    return System(np.array([1, 1]), np.array([[0.0, 0.0, 0.0], [0.11, 0.07, distance]]))


def hydrogen_cell() -> System:
    return replace(hydrogen().moved([1.8, 1.7, 1.3]), cell=np.diag([4.2, 4.0, 4.4]))


def silicon_cell() -> System:
    half = 5.431 / 2
    cell = half * (np.ones((3, 3)) - np.eye(3))
    return System(np.array([14, 14]), np.array([[0, 0, 0], [half / 2 + 0.08, half / 2, half / 2 - 0.05]]), cell)


def rigid_waters(side: int = 4) -> System:
    """Water at the density of the liquid, each with the TIP3P geometry."""
    angle = np.deg2rad(104.52) / 2
    molecule = 0.9572 * np.array([[0, 0, 0], [np.sin(angle), np.cos(angle), 0], [-np.sin(angle), np.cos(angle), 0]])
    rng = np.random.default_rng(13)
    sites = _lattice(side, [[0.5, 0.5, 0.5]]) * 3.1
    turns = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in sites]
    first = 3 * np.arange(len(sites))[:, None, None]
    numbers = np.tile([8, 1, 1], len(sites))
    return System(
        numbers,
        np.vstack([site + molecule @ turn for site, turn in zip(sites, turns, strict=True)]),
        np.eye(3) * side * 3.1,
        "metal",
        types=numbers,
        topology={
            "bonds": (first + np.array([[0, 1], [0, 2]])).reshape(-1, 2),
            "angles": (first + np.array([[1, 0, 2]])).reshape(-1, 3),
        },
    )
