"""Signed proper torsions via the two local drivers."""

import gc

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_MD")

import atomiverse as atv
import molpy

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0). Periodic lj box 10 x 11 x 12,
# unit mass, pair_style zero 2.5, neighbor 0.3 bin, dihedral_style quadratic.
# Type t (1-based) joins IDs t through t+3. run 0 with thermo_modify norm no.
# xyz, (K, degrees), pe = edihed, f by ID, volume * pressure NULL dihedral
# in xx yy zz xy xz yz order. The cut cases have central bond along x, so
# all Fx and Wxx, Wxy, Wxz vanish analytically (cancellation below 2e-15).
_CASES = [
    pytest.param(
        [
            [9.1, 5.962458588500292, 5.874829011099654],
            [9.79, 5.275515754477864, 6.562319094030781],
            [0.4800000000000004, 4.364681876124361, 6.183432784055872],
            [1.17, 4.3228884707267765, 5.28708636366592],
            [1.8599999999999994, 5.324198597724854, 4.849038785385486],
        ],
        [[1.75, 37], [0.62, -68]],
        2.0284949144000763,
        [
            0.3642426289458287,
            0.3023361088941984,
            -0.06347697455571799,
            0.9805851428776221,
            0.21622529915738886,
            1.265969258133537,
            -3.1648209475548597,
            -0.5213118952947953,
            -2.6033796084582983,
            3.4040924512826685,
            -0.5442229185946001,
            2.6458171377722213,
            -1.5840992755512595,
            0.5469734058378082,
            -1.2449298128917414,
        ],
        [
            -1.0164917854065016,
            1.2275859801668048,
            -0.2110941947603019,
            -0.18710980046669168,
            -0.6783098799530216,
            -0.2534430233905183,
        ],
        id="helix1",
    ),
    pytest.param(
        [[9.1, 5.7, 4], [9.7, 4.7, 4], [0.8, 4.7, 4], [1.12, 3.6, 4.1]],
        [[2.25, -169]],
        0.17974984640966138,
        [
            0,
            0,
            -1.271907472140542,
            0,
            -0.030328643150892898,
            1.6320601095573857,
            0,
            0.13458335398208687,
            0.7866491817262675,
            0,
            -0.10425471083119398,
            -1.1468018191431113,
        ],
        [0, 0.11468018191431338, -0.1146801819143107, 0, 0, -0.010425471083119309],
        id="cut1",
    ),
    pytest.param(
        [[3, 4, 4], [4, 4, 4], [4, 5, 4], [4, 5, 5]],
        [[1.5, -90]],
        14.804406601634037,
        [0, 0, 9.42477796076938, 0, 0, -9.42477796076938, 9.42477796076938, 0, 0, -9.42477796076938, 0, 0],
        [0, 0, 0, 0, -9.42477796076938, 0],
        id="tie1",
    ),
    pytest.param(
        [
            [9.1, 5.962458588500292, 5.525170988900347],
            [9.79, 5.275515754477864, 4.837680905969219],
            [0.4800000000000004, 4.364681876124361, 5.216567215944129],
            [1.17, 4.3228884707267765, 6.11291363633408],
            [1.8599999999999994, 5.324198597724854, 6.550961214614515],
        ],
        [[1.75, 37], [0.62, -68]],
        3.7525646405056015,
        [
            3.934756696200904,
            3.266007145889825,
            0.6857144958857395,
            -9.302637558950966,
            -6.5372298415346535,
            1.2259337252213687,
            10.337675744734998,
            5.227010528000673,
            -5.646163536473699,
            -5.480214093142957,
            -1.7795452580165603,
            4.135649324358656,
            0.5104192111580204,
            -0.17624257433928492,
            -0.4011340089920663,
        ],
        [
            -2.0881135379516422,
            -0.8307146908419484,
            2.9188282287935894,
            -1.4675022512886806,
            0.507852826673353,
            1.654502964386876,
        ],
        id="helix-1",
    ),
    pytest.param(
        [[9.1, 5.7, 4], [9.7, 4.7, 4], [0.8, 4.7, 4], [1.12, 3.6, 3.9]],
        [[2.25, 169]],
        0.17974984640966138,
        [
            0,
            0,
            1.2719074721405474,
            0,
            -0.030328643150892898,
            -1.632060109557393,
            0,
            0.13458335398208687,
            -0.786649181726271,
            0,
            -0.10425471083119398,
            1.1468018191431164,
        ],
        [0, 0.11468018191431338, -0.11468018191431174, 0, 0, 0.010425471083119309],
        id="cut-1",
    ),
    pytest.param(
        [[3, 4, 4], [4, 4, 4], [4, 5, 4], [4, 5, 3]],
        [[1.5, 90]],
        14.804406601634037,
        [0, 0, -9.42477796076938, 0, 0, 9.42477796076938, 9.42477796076938, 0, 0, -9.42477796076938, 0, 0],
        [0, 0, 0, 0, 9.42477796076938, 0],
        id="tie-1",
    ),
    pytest.param(
        [[3, 4, 4], [4, 4, 4], [4, 5, 4], [4, 5, 5]],
        [[1.5, 90]],
        0,
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        id="equilibrium",
    ),
    pytest.param(
        [
            [9.1, 5.962458588500292, 5.525170988900347],
            [9.79, 5.275515754477864, 4.837680905969219],
            [0.4800000000000004, 4.364681876124361, 5.216567215944129],
            [1.17, 4.3228884707267765, 6.11291363633408],
            [1.8599999999999994, 5.324198597724854, 6.550961214614515],
        ],
        [[0, 37], [0, -68]],
        0,
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        id="inactive",
    ),
]


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
@pytest.mark.parametrize("xyz, coefficients, energy, force, stress", _CASES)
@pytest.mark.parametrize("copies", [1, 9])
def test_run_signed_torsions(driver, xyz, coefficients, energy, force, stress, copies):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([10.0, 11.0, 12.0])
    atoms = molpy.Block()
    for axis, col in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, col.copy())
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    tuples = molpy.Block()
    # Repeating each pinned term makes batches share endpoints. By
    # superposition every extensive output grows by the same factor.
    types = np.tile(np.arange(len(coefficients), dtype=np.uint32), copies)
    for offset, name in enumerate(("atomi", "atomj", "atomk", "atoml")):
        tuples.insert(name, types + offset)
    tuples.insert("type_id", types)
    frame["dihedrals"] = tuples
    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    stiffness, degrees = np.array(coefficients).T
    sim.set_evaluator(atv.potentials.dihedral.Quadratic(K=stiffness.tolist(), phi0=np.radians(degrees).tolist()))
    gc.collect()
    if driver is atv.md.MD:
        sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        sim.set_thermo(1, keywords=["pe", "press"])
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[np.argsort(atoms["tag"])]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_dihedral"], forces.ravel(), frame.meta["stress"]]
    expected = copies * np.r_[energy, energy, force, stress]
    nonzero = expected != 0
    np.testing.assert_allclose(actual[nonzero], expected[nonzero], rtol=1e-8, atol=0)
    # With b along x only Wxy and Wxz need cancellation of moments.
    cancellation = np.zeros_like(nonzero)
    if stress[1] != 0 and stress[0] == 0:
        cancellation[-3:-1] = True
        np.testing.assert_allclose(actual[cancellation], 0, rtol=0, atol=2e-15)
    np.testing.assert_array_equal(actual[~(nonzero | cancellation)], 0)


@pytest.mark.parametrize("name", ["K", "phi0"])
def test_coefficients_are_read_only_snapshots(name):
    tables = {"K": [1.5, 0.0, 2.0], "phi0": [-0.25, 4.0, 1.5]}
    term = atv.potentials.dihedral.Quadratic(**tables)
    values = getattr(term, name)
    assert values == tables[name]
    values[1] = 42.0
    assert getattr(term, name) == tables[name]
    with pytest.raises(AttributeError):
        setattr(term, name, values)


@pytest.mark.parametrize("stiffness, target", [([], []), ([1], []), ([-1], [0]), ([np.inf], [0]), ([0], [np.nan])])
def test_constructor_rejects_invalid_coefficients(stiffness, target):
    with pytest.raises(ValueError, match="DihedralQuadratic"):
        atv.potentials.dihedral.Quadratic(stiffness, target)
