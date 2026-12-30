"""Ordered umbrella energy, forces and extensive virial through the Frame API."""

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), metal, full, periodic [0,40)^3,
# newton on, mass 12, pair_style zero 8, improper_style umbrella. Coefficients
# (1.5,0 deg), (2.25,37 deg). create_bonds single/improper with the rows below
# incremented by one. run 0, norm no. pe = eimp, gather_atoms f by ID,
# compute pressure NULL improper times volume / nktv2p in xx yy zz xy xz yz.
_P = [(4, 4, 4), (4.75, 4.5, 4.25), (5.3, 4.2, 5.4), (6.4, 5.5, 5.8)]
_M = [*_P[:3], (2.75, 3.5, 3.25)]
_WRAP = [((x - 4.5) % 40, y, z) for x, y, z in _P]
_FLAT = [(4, 4, 4), (5, 4, 4), (4, 5, 4), (3, 3, 4)]
_ZERO = (0, 0, 1, 2, 3)
_TILT = (1, 0, 1, 2, 3)
_SWAP = (1, 0, 1, 3, 2)

_POSITIVE = (
    2.9897962806190916,
    [
        -0.056176875308896576,
        0.07026168559885419,
        0.04984973446513691,
        0.06770790914012156,
        -0.07552036019475099,
        -0.052083007030862716,
        0.023972575774999845,
        -0.02673864221057676,
        -0.01844044290384601,
        -0.035503609606224826,
        0.03199731680647355,
        0.020673715469571818,
    ],
    [
        -0.003263382692348639,
        0.004888066670219481,
        -0.0016246839778708347,
        -0.014606944684276478,
        -0.013417913921174479,
        0.0012809811081571645,
    ],
)
_NEGATIVE = (
    0.12471428678759265,
    [
        0.04834659381640953,
        -0.05588956971880103,
        -0.03896473858160066,
        -0.019944050270589004,
        0.02224528684027234,
        0.015341577131222304,
        -0.008351779845305276,
        0.009315446750532813,
        0.006424446034850203,
        -0.020050763700515246,
        0.024328836127995877,
        0.017198715415528157,
    ],
    [
        -0.0007518968761945563,
        0.0008213147062447954,
        -6.94178300502564e-05,
        -0.001616999254097938,
        -0.0016404315756882032,
        0.00035632006481711373,
    ],
)
_TILTED = (
    9.972901941271171,
    [
        -0.41688889481613534,
        0.521412347984159,
        0.36993514847127096,
        0.5024607591028901,
        -0.5604370005378391,
        -0.3865082762329922,
        0.1779006141901423,
        -0.1984276081351588,
        -0.1368466263001093,
        -0.26347247847689714,
        0.2374522606888389,
        0.15341975406183053,
    ],
    [
        -0.02421758057020068,
        0.03627436913730701,
        -0.012056788567106182,
        -0.10839821532587236,
        -0.09957441161649283,
        0.009506167716227809,
    ],
)
_ROLE = (
    9.718620005483615,
    [
        -1.420475186118067,
        2.399889583852441,
        0.4886261675231099,
        1.7309018710279511,
        -2.4727169586113584,
        -0.24727169586113684,
        0.5822396888278009,
        -1.2024103020092034,
        -0.3688782393387856,
        -0.8926663737376852,
        1.275237676768121,
        0.12752376767681256,
    ],
    [
        -0.08731129822334033,
        0.4360159754446614,
        -0.34870467722132165,
        -0.3571006873269921,
        -0.35893844061192376,
        -0.0061258442831067655,
    ],
)
_OPPOSED = (
    0.008817531907492779,
    [
        -0.021929461989980453,
        0.043858923979960905,
        0.2275181681460472,
        0.0,
        0.0,
        0.024670644738728008,
        0.0,
        0.0,
        -0.19736515790982406,
        0.021929461989980453,
        -0.043858923979960905,
        -0.05482365497495113,
    ],
    [
        0.02192946198998046,
        0.08771784795992182,
        -0.10964730994990227,
        -0.04385892397996092,
        0.04385892397996089,
        -0.08771784795992181,
    ],
)

# Reflection in z reverses fz and the two cross terms containing z.
_MIRROR = (
    _TILTED[0],
    np.asarray(_TILTED[1]).reshape(-1, 3) * [1, 1, -1],
    np.asarray(_TILTED[2]) * [1, 1, 1, 1, -1, -1],
)
_SHARED = tuple(np.add(a, b) for a, b in zip(_POSITIVE, _ROLE, strict=True))
_MIXED = (_POSITIVE[0] + _NEGATIVE[0], _POSITIVE[1] + _NEGATIVE[1], np.add(_POSITIVE[2], _NEGATIVE[2]))


@pytest.mark.parametrize("use_md", [False, True])
@pytest.mark.parametrize(
    "xyz, rows, expected",
    [
        (_P, [_ZERO], _POSITIVE),
        (_M, [_TILT], _NEGATIVE),
        (_FLAT, [_ZERO], (0.0, [0.0] * 12, [0.0] * 6)),
        (_FLAT, [_TILT], (0.12594828131178126, [0.0] * 12, [0.0] * 6)),
        (_WRAP, [_TILT], _TILTED),
        ([(x, y, 8 - z) for x, y, z in _WRAP], [_TILT], _MIRROR),
        (_WRAP, [_SWAP], _ROLE),
        (_WRAP, [_ZERO, _SWAP], _SHARED),
        (_WRAP + [(x + 10, y, z) for x, y, z in _M], [_ZERO, (1, 4, 5, 6, 7)], _MIXED),
        # Normalizing IJ and IK reverses the sign of the projection sum.
        ([(4, 4, 4), (8, 4, 4), (4, 5, 4), (5, 2, 6)], [_TILT], _OPPOSED),
    ],
    ids=["positive", "negative", "planar", "barrier", "wrapped", "reflected", "swapped", "shared", "mixed", "opposed"],
)
def test_run_ordered_umbrella(xyz, rows, expected, use_md):
    n = len(xyz)
    order = np.arange(n).reshape(-1, 4)[:, [2, 0, 3, 1]].ravel()
    tags = np.arange(n, dtype=np.int32)[::-1] * 7 + 3
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(40.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.array(xyz, dtype=float)[order].T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("tag", tags[order])
    atoms.insert("mass", np.full(n, 12.0))
    frame["atoms"] = atoms
    block = molpy.Block()
    types, *ends = np.asarray(rows, dtype=np.uint32).T
    block.insert("type_id", types.copy())
    inverse = np.argsort(order).astype(np.uint32)
    for name, end in zip(("atomi", "atomj", "atomk", "atoml"), ends, strict=True):
        block.insert(name, inverse[end])
    frame["impropers"] = block
    driver = atv.md.MD(dt=0.001, units="metal") if use_md else atv.Evaluate(units="metal")
    driver.set_evaluator(atv.potentials.improper.Umbrella(K=[1.5, 2.25], w0=[0.0, math.radians(37)]))
    if use_md:
        driver.run(frame, 0)
    else:
        driver.run(frame)
    energy, forces, stress = expected
    for key in ("energy", "energy_improper"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    actual = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    by_tag = np.argsort(np.asarray(frame["atoms"]["tag"]))
    np.testing.assert_allclose(actual[by_tag], np.asarray(forces).reshape(n, 3)[np.argsort(tags)], rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], stress, rtol=1e-8, atol=0)


def test_read_only_coefficients():
    term = atv.potentials.improper.Umbrella([2.0], [0.2])
    for name, expected in (("K", 2.0), ("w0", 0.2)):
        getattr(term, name)[0] = 9.0
        assert getattr(term, name) == [expected]
        with pytest.raises(AttributeError):
            setattr(term, name, [9.0])
