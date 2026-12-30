"""Public expanded FENE constructor and signed force."""

import math

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_MD")

import atomiverse as atv
import molpy
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.bond import FeneExpand
from test_pair_mirrors import DEVICES, _frame


def test_constructor_requires_matching_types():
    with pytest.raises(ValueError, match="equal nonempty"):
        FeneExpand([30], [1.5], [1], [1], [])


@pytest.mark.parametrize("driver", [MD, Evaluate])
@pytest.mark.parametrize("device", DEVICES)
def test_run_uses_signed_shift(driver, device):
    frame = _frame([(0, 0, 0), (0.5, 0, 0)], [0, 0], None, bonds=[(0, 1)])
    sim = driver(device=device, units="lj")
    sim.set_neighbor(NeighborList(3.0, 0.3))
    sim.set_evaluator(FeneExpand([30], [1.5], [1], [1], [1.5]))
    if driver is MD:
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    assert frame.meta["energy"] == pytest.approx(1 - 33.75 * math.log(5 / 9), rel=1e-12)
    np.testing.assert_allclose(frame["atoms"]["fx"], [-30, 30], rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_evaluate_selects_per_type_coefficients(device):
    frame = _frame([(0, 0, 0), (1, 0, 0), (2.25, 0, 0)], [0] * 3, None, bonds=[(0, 1), (1, 2)])
    frame["bonds"].insert("type_id", np.array([0, 1], dtype=np.uint64))
    sim = Evaluate(device=device, units="lj")
    sim.set_evaluator(FeneExpand([30, 12], [1.5, 2], [1, 0], [1, 1], [0, 0.25]))
    sim.run(frame)
    # Both shifted lengths equal one. Only the first bond has a core.
    expected = 1 - 33.75 * math.log(5 / 9) - 24 * math.log(0.75)
    assert frame.meta["energy"] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(frame["atoms"]["fx"], [30, -14, -16], rtol=1e-12)


# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, bond_style fene,
# special_bonds fene, pair_style zero 2.5 or shifted lj/cut as below.
# run 0, thermo_modify norm no, pe, ebond, epair, gather_atoms f (ID order),
# compute pressure NULL pair bond times volume (xx, yy, zz, xy, xz, yz).
_XYZ = [[0.25, 1.125, 2.25], [11.5, 1.625, 1.875], [11.625, 2, 2.75], [10.875, 2.375, 3.125], [10.125, 1.625, 3.25]]
_TYPES = [[30, 1.5, 0.8, 1], [17, 1.8, 1.35, 0.91], [23, 1.6, 0, 1.05]]


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
@pytest.mark.parametrize(
    "xyz, rows, pair, energies, forces, virial",
    [
        pytest.param(
            _XYZ,
            _TYPES,
            False,
            (41.23364106470598, 41.23364106470598, 0),
            [
                [-16.181278668816077, 10.78751911254405, -8.090639334408039],
                [17.719536663096463, -6.172745129702896, 18.858445294370732],
                [-27.26877511008519, 8.250484575061249, 2.097452597939709],
                [25.730517115804805, -12.865258557902402, -12.865258557902402],
                [0, 0, 0],
            ],
            [
                -31.626129087750712,
                -11.948771759050858,
                -17.280291924583768,
                17.162736504979698,
                2.2349886726254375,
                -4.817079526995391,
            ],
            id="typed",
        ),
        pytest.param(
            _XYZ,
            _TYPES,
            True,
            (41.93381382992923, 41.23364106470598, 0.7001727652232519),
            [
                [-15.529423679186213, 9.87492212706224, -8.61212332611193],
                [17.719536663096463, -6.172745129702896, 18.858445294370732],
                [-27.920630099715055, 9.16308156054306, 2.6189365896436003],
                [34.87970011646239, -3.716075557244819, -14.390122391345333],
                [-9.149183000657583, -9.149183000657583, 1.5248638334429305],
            ],
            [
                -24.356832468738865,
                -4.288362146261088,
                -16.82894194955146,
                23.454250639546753,
                0.7654133027283079,
                -5.504428909336685,
            ],
            id="combined",
        ),
        pytest.param(
            _XYZ,
            [(k, r0, 0, sigma) for k, r0, _, sigma in _TYPES],
            False,
            (39.588166785619464, 39.588166785619464, 0),
            [
                [-39.036144578313255, 26.024096385542173, -19.518072289156628],
                [42.00621737421511, -17.113877997836592, 40.308581860469644],
                [-28.700589911706665, 3.9550401701968223, -7.925251013410618],
                [25.730517115804805, -12.865258557902402, -12.865258557902402],
                [0, 0, 0],
            ],
            [
                -48.94625537007629,
                -21.177852047374078,
                -30.33544494254603,
                28.053238909120232,
                -7.5884239948547965,
                -2.8618769038774694,
            ],
            id="zero",
        ),
        pytest.param(
            _XYZ,
            [(k, r0, 0, sigma) for k, r0, _, sigma in _TYPES],
            True,
            (40.288339550842714, 39.588166785619464, 0.7001727652232519),
            [
                [-38.384289588683394, 25.111499400060364, -20.03955628086052],
                [42.00621737421511, -17.113877997836592, 40.308581860469644],
                [-29.35244490133653, 4.867637155678632, -7.403767021706726],
                [34.87970011646239, -3.716075557244819, -14.390122391345333],
                [-9.149183000657583, -9.149183000657583, 1.5248638334429305],
            ],
            [
                -41.67695875106445,
                -13.51744243458431,
                -29.884094967513718,
                34.344753043687284,
                -9.057999364751925,
                -3.5492262862187625,
            ],
            id="zero_plus_pair",
        ),
        pytest.param(
            _XYZ,
            [_TYPES[0], [17, 1.8, 1.35, 0.78], _TYPES[2]],
            False,
            (40.9606948907865, 40.9606948907865, 0),
            [
                [-16.181278668816077, 10.78751911254405, -8.090639334408039],
                [19.151351464717937, -1.87730072483847, 28.88114890572106],
                [-28.700589911706665, 3.9550401701968223, -7.925251013410618],
                [25.730517115804805, -12.865258557902402, -12.865258557902402],
                [0, 0, 0],
            ],
            [
                -31.805105937953392,
                -13.559563410875018,
                -26.050157584515308,
                16.625805954371643,
                0.9821507212066471,
                -8.575593381251764,
            ],
            id="sigma",
        ),
        pytest.param(
            [[2, 3, 4], [3, 3, 4]],
            _TYPES[:1],
            False,
            (20.637799940446516, 20.637799940446516, 0),
            [
                [34.8, 0, 0],
                [-34.8, 0, 0],
            ],
            [-34.8, 0, 0, 0, 0, 0],
            id="axial",
        ),
    ],
)
def test_run_bonded_wca(driver, xyz, rows, pair, energies, forces, virial):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    atoms = molpy.Block()
    for key, column in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    indices = np.arange(len(rows), dtype=np.uint64)
    bonds.insert("atomi", indices)
    bonds.insert("atomj", indices + 1)
    bonds.insert("type_id", indices)
    frame["bonds"] = bonds

    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    k, r0, epsilon, sigma = zip(*rows, strict=True)
    sim.set_evaluator(atv.potentials.bond.FeneExpand(K=k, R0=r0, epsilon=epsilon, sigma=sigma))
    if pair:
        # Only 1–3 and 4–5 contribute, even when every bonded epsilon is zero.
        sim.set_evaluator(
            atv.potentials.pair.LJCut(0.35, 1.1, 2 ** (1 / 6) * 1.1, s12=0, s13=1, s14=1, energy_shift=True)
        )
    if driver is atv.md.MD:
        sim.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)

    # Zero absolute tolerance requires exact zeros on the axis and free atom.
    np.testing.assert_allclose(
        [frame.meta[key] for key in ("energy", "energy_bond", "energy_pair")], energies, rtol=1e-8, atol=0
    )
    actual = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    np.testing.assert_allclose(actual, forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)
