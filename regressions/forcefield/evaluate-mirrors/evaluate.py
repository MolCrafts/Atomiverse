"""Replay the archived single points via Python Evaluate, outside pytest."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse import Evaluate
from atomiverse.longrange import KSpacePME, KSpacePPPM
from atomiverse.md import FixEfield
from atomiverse.neighbor import NeighborList
from atomiverse.potentials import angle, bond, dihedral, pair

CHAIN = [(4, 4, 4), (5.125, 4.5, 4.375), (5.75, 5.625, 5.25), (6.25, 6.25, 6.125)]
DIMER = [(4, 4, 4), (4.75, 4.5, 4.25)]
BONDS = [(0, 1), (1, 2), (2, 3)]
ANGLES = [(0, 1, 2), (1, 2, 3)]


def frame(xyz, charges=None, topology=None, images=None, units="lj", side=12):
    f = molpy.Frame()
    f.meta["units_style"] = units
    f.box = molpy.Box.cube(side)
    atoms = molpy.Block()
    for key, col in zip("xyz", zip(*xyz), strict=True):
        atoms.insert(key, np.array(col, dtype=np.float64))
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    if charges is not None:
        atoms.insert("charge", np.array(charges, dtype=np.float64))
    if images is not None:
        for key, col in zip(("ix", "iy", "iz"), zip(*images), strict=True):
            atoms.insert(key, np.array(col, dtype=np.int32))
    f["atoms"] = atoms
    if topology:
        name, indices, types = topology
        block = molpy.Block()
        for letter, col in zip("ijkl", zip(*indices)):
            block.insert("atom" + letter, np.array(col, dtype=np.uint64))
        block.insert("type_id", np.array(types, dtype=np.uint64))
        f[name] = block
    return f


def cases():
    yield (
        "born",
        frame(DIMER),
        [pair.Born([0], [0], [10], [0.3], [0.5], [0.2], [0.1], 3)],
        3,
    )
    for name, k in (("bond", 3.2), ("mutation", 3.3)):
        yield (
            name,
            frame(CHAIN, topology=("bonds", BONDS, [0, 1, 0])),
            [bond.Harmonic([k, 2.1], [1.1, 1.3])],
            None,
        )
    for name, term in (
        ("angle", angle.Harmonic([2.3, 1.2], np.radians([112, 98]).tolist())),
        ("cosine", angle.Cosine([2.3, 1.2])),
    ):
        yield name, frame(CHAIN, topology=("angles", ANGLES, [0, 1])), [term], None
    yield (
        "dihedral",
        frame(CHAIN, topology=("dihedrals", [(0, 1, 2, 3)], [0])),
        [dihedral.MultiHarmonic([[0.5, -1.3, 0.8, 0.4, -0.2]])],
        None,
    )
    for units in ("lj", "metal"):
        f = frame(DIMER, [0.75, -0.5], images=[(1, -1, 0), (0, 0, 1)], units=units)
        yield f"field-{units}", f, [FixEfield(0.1, -0.2, 0.35)], None
    for name, mesh in (
        ("pppm", KSpacePPPM(0.35, order=6, mesh=(32, 32, 32))),
        ("spacing", KSpacePPPM(0.35, 0.375, 6)),
        ("coarse", KSpacePME(0.35, 0.75, 6)),
        ("pme", KSpacePME(0.35, 0.25, 10)),
    ):
        real = pair.LJCutCoulLong([pair.LJTypeCoeff(0, 0, 0.1, 1)], 0.35, 3)
        yield name, frame([(4, 4, 4), (8.25, 7.125, 6.375)], [1, -1]), [real, mesh], 3
    for name, weights in (
        ("ordinary", (1,) * 6),
        ("scaled", (0.25, 0.5, 0.75, 0.875, 0.625, 0.375)),
    ):
        real = pair.LJCutCoulLong([pair.LJTypeCoeff(0, 0, 1, 1)], 0.32, 7)
        real.set_energy_shift(False).set_special_bonds(*weights)
        f = frame(
            CHAIN, [0.003, -0.002, 0.002, -0.003], ("bonds", BONDS, [0] * 3), side=16
        )
        yield name, f, [real, KSpacePPPM(0.32, 0.5, 6)], 7


def replay(device):
    for name, f, terms, cutoff in cases():
        driver = Evaluate(device=device, units=f.meta["units_style"])
        if cutoff:
            driver.set_neighbor(NeighborList(cutoff, 0.5))
        for term in terms:
            driver.set_evaluator(term)
        driver.run(f)
        forces = np.column_stack([f["atoms"][k] for k in ("fx", "fy", "fz")])
        record = np.array([f.meta["energy"], *forces.ravel(), *f.meta["stress"]])
        print(
            json.dumps({device: name, "values": record.tolist()}, allow_nan=False),
            flush=True,
        )
        yield name, record


def checked(rows, expected):
    records = {}
    for name, values in rows:
        if name in records:
            raise ValueError(f"Duplicate case {name}")
        record = np.asarray(values, dtype=float)
        if record.shape != (len(expected[name]),) or not np.isfinite(record).all():
            raise ValueError(f"Invalid array for {name}")
        records[name] = record
    missing = expected.keys() - records.keys()
    if missing:
        raise ValueError(f"Missing cases {sorted(missing)}")
    records["shells"] = records["scaled"] - records["ordinary"]
    return records


if __name__ == "__main__":
    pins = json.loads(Path(__file__).with_name("pins.json").read_text())
    assert pins.pop("version") == 20250722
    np.testing.assert_allclose(pins["ewald8"], pins["ewald12"], rtol=1e-12, atol=0)
    del pins["ewald8"]
    pins["pme"] = pins.pop("ewald12")
    pins["spacing"] = pins["pppm"]
    expected = dict(pins, mutation=pins["bond"], coarse=pins["pme"])
    pins["shells"] = np.subtract(pins["scaled"], pins["ordinary"])
    with Path(sys.argv[1]).open() as stream:
        native = checked(
            ((row["native"], row["values"]) for row in map(json.loads, stream)),
            expected,
        )
    cpu = checked(replay("cpu"), expected)
    comparisons = [(native, ()), (cpu, (native,))]
    for device in sys.argv[2:]:
        comparisons.append((checked(replay(device), expected), (native, cpu)))
    for results, references in comparisons:
        for key, values in results.items():
            for reference in references:
                np.testing.assert_allclose(
                    values, reference[key], rtol=1e-9, atol=0, err_msg=key
                )
            if key == "mutation":
                assert not np.allclose(values, pins["bond"], rtol=1e-8, atol=0)
            elif key == "coarse":
                assert np.linalg.norm(values - pins["pme"]) > np.linalg.norm(
                    results["pme"] - pins["pme"]
                )
            else:
                np.testing.assert_allclose(
                    values, pins[key], rtol=1e-8, atol=0, err_msg=key
                )
