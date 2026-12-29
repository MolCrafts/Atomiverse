"""Integrated colloid energy, force and virial through both local drivers."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 (2025.7.22.4.0), units lj, p p p, pair_style colloid 4.
# Add 1 to each type for pair_coeff and create_atoms. run 0 with shift no/yes,
# thermo_modify norm no: pe = epair = evdwl, gather_atoms f by id and
# volume times compute pressure NULL pair (xx, yy, zz, xy, xz, yz).
_COEFFS = {
    (0, 0): (144, 1, 0, 0, 3),
    (0, 1): (71, 0.94, 0, 1.2, 3.2),
    (0, 2): (76, 1.03, 0, 2, 3.6),
    (1, 1): (38, 0.95, 1.2, 1.2),
    (1, 2): (42, 0.91, 1.2, 2, 4),
    (2, 2): (45, 1.02, 2, 2),
}
_XYZ = np.array(
    [
        [0.35, 1.2, 1.9],
        [12.02, 1.57, 2.12],
        [4.1, 6.3, 6.2],
        [5.98, 6.01, 6.61],
        [8.1, 11.4, 11.2],
        [9.31, 11.69, 10.89],
    ]
)
_TYPES = np.array([1, 2, 2, 0, 0, 0], dtype=np.uint64)
_FORCES = np.array(
    [
        -0.6075579669613159,
        0.09647916213548796,
        0.057365988296776665,
        0.6075579669613159,
        -0.09647916213548796,
        -0.057365988296776665,
        0.7553144039347134,
        -0.11651126443673766,
        0.1647228221346981,
        -0.7553144039347134,
        0.11651126443673766,
        -0.1647228221346981,
        2.1854349459881646,
        0.5237819292037731,
        -0.5599048208729981,
        -2.1854349459881646,
        -0.5237819292037731,
        0.5599048208729981,
    ]
).reshape(-1, 3)
_PINS = [
    (
        [0, 1],
        (-0.2105434604093654, -0.20536363964138987),
        [
            -1.415610063019866,
            -0.03569728999013056,
            -0.01262051742529087,
            0.224796447775687,
            0.13366275273148964,
            -0.021225415669807377,
        ],
    ),
    (
        [2, 3],
        (-0.5783767803257231, -0.5676021773001353),
        [
            -1.4199910793972617,
            -0.03378826668665391,
            -0.06753635707522633,
            0.21904117714106694,
            -0.3096789056132325,
            0.04776961841906247,
        ],
    ),
    (
        [4, 5],
        (-0.697356746595959, -0.6918773048517203),
        [
            -2.644376284645681,
            -0.15189675946909456,
            -0.17357049447062867,
            -0.6337761343365652,
            0.6774848332563287,
            0.16237239805316864,
        ],
    ),
    (
        range(6),
        (-1.4862769873310477, -1.4648431217932454),
        [
            -5.479977427062807,
            -0.22138231614587914,
            -0.25372736897114545,
            -0.18993850941981139,
            0.5014686803745854,
            0.18891660080242373,
        ],
    ),
    (
        [1, 0, 3, 2, 5, 4],
        (-1.4862769873310477, -1.4648431217932454),
        [
            -5.479977427062808,
            -0.22138231614587914,
            -0.25372736897114545,
            -0.18993850941981139,
            0.5014686803745854,
            0.18891660080242373,
        ],
    ),
]


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
@pytest.mark.parametrize("shift", [False, True])
@pytest.mark.parametrize(
    "indices, energies, virial", _PINS, ids=["spheres", "mixed-pair", "points", "mixture", "reverse"]
)
def test_colloid_run(driver, shift, indices, energies, virial):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([14.0, 15.0, 16.0])
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, len(indices) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(indices)))
    atoms.insert("type_id", _TYPES[indices])
    for key, column in zip("xyz", _XYZ[indices].T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(4, 0.3))
    sim.set_evaluator(atv.potentials.pair.Colloid(_COEFFS, 4, shift=shift))
    gc.collect()
    if driver is atv.md.MD:
        sim.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
        np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)
    rows = np.argsort(frame["atoms"]["tag"])
    forces = np.column_stack([frame["atoms"]["f" + axis][rows] for axis in "xyz"])
    np.testing.assert_allclose(forces, _FORCES[indices], rtol=1e-8, atol=0)
    np.testing.assert_allclose([frame.meta["energy"], frame.meta["energy_pair"]], energies[shift], rtol=1e-8, atol=0)


def test_colloid_resolved_cutoff():
    pair = atv.potentials.pair.Colloid({(0, 0): (144, 1, 0, 0, 3)}, 4)
    assert pair.cutoff == 3
    with pytest.raises(AttributeError):
        pair.cutoff = 5
    with pytest.raises(ValueError, match="four or five"):
        atv.potentials.pair.Colloid({(0, 0): (144, 1, 0)}, 4)
