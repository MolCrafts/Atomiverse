"""LAMMPS 2025-07-22, units lj, periodic 12-cube and the bath_frame atoms.

Shifted lj/cut 2.5, epsilon=sigma=1, skin 0.3, timestep 0.002, fix nve,
fix bath all temp/berendsen 1.5 1.5 0.02 or 2 0.25 0.02. Run 6 start 0
stop 6, thermo_modify norm no. Pins from thermo pe/ke/temp, extract_fix
bath (global scalar) and gather_atoms in tag order.
"""

import atomiverse as atv
import numpy as np
import pytest
from _bath import bath_frame
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

PINS = {
    "fixed": {
        "pe": -1.3527757713201667,
        "ke": 3.7704735099827733,
        "temp": 1.256824503327591,
        "work": -0.6750122763981378,
        "x": [
            2.0127996204332455,
            2.0127328865857406,
            2.0126602232830018,
            3.2371706845018946,
            2.237405255607939,
            2.112388413268089,
            2.2500296950648604,
            3.37486185780632,
            2.4999513634489103,
        ],
        "v": [
            1.1371466533424122,
            1.1257813516763948,
            1.1133100190355185,
            -1.1421245959452968,
            -1.1022039606666794,
            -1.1050112907784753,
            0.004977942602884616,
            -0.023577391009715204,
            -0.008298728257043135,
        ],
        "f": [
            2.561391276071838,
            1.6545797403689684,
            0.6290318530797672,
            -2.9428845619783304,
            0.2542436072841643,
            0.04217738038553101,
            0.38149328590649245,
            -1.9088233476531327,
            -0.6712092334652981,
        ],
    },
    "ramp": {
        "pe": -1.35087098279804,
        "ke": 2.9115283992707672,
        "temp": 0.9705094664235892,
        "work": 0.1820286159871782,
        "x": [
            2.012546410671869,
            2.0124817306961322,
            2.012411304313073,
            3.2374248071502674,
            2.2376521602920185,
            2.1126358355050234,
            2.2500287821778646,
            3.374866109011849,
            2.4999528601819034,
        ],
        "v": [
            0.9995335215610766,
            0.9893526270799465,
            0.9781788561292936,
            -1.0039899250975322,
            -0.9682324560929566,
            -0.9707450754702855,
            0.004456403536455741,
            -0.021120170986989754,
            -0.007433780659008108,
        ],
        "f": [
            2.560685235213208,
            1.653521199776191,
            0.6293809082087846,
            -2.94265243529606,
            0.2536671841272258,
            0.041286162655976705,
            0.3819672000828518,
            -1.9071883839034167,
            -0.6706670708647613,
        ],
    },
}


@pytest.mark.parametrize("chunks", [(6,), (0, 6), (0, 1, 2, 3)])
@pytest.mark.parametrize("case,start,stop", [("fixed", 1.5, None), ("ramp", 2.0, 0.25)])
def test_shifted_lj_by_tag(chunks, case, start, stop):
    frame = bath_frame(interacting=True)
    md = atv.md.MD(device="cpu", units="lj")
    # Verlet must override the bath's constructor timestep.
    md.set_thermostat(atv.md.thermostat.Berendsen(start, 0.02, 0.001, T_stop=stop))
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    if len(chunks) > 2:
        md.set_run_span(0, 6)
    for n in chunks:
        md.run(frame, n)
    pin = PINS[case]
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], [1, 2, 3])
    for key, prefix in [("x", ""), ("v", "v"), ("f", "f")]:
        actual = np.column_stack([atoms[prefix + c] for c in "xyz"])[order]
        np.testing.assert_allclose(actual.ravel(), pin[key], rtol=1e-8, atol=0)
    meta = frame.meta
    assert meta["energy"] == pytest.approx(pin["pe"], rel=1e-8)
    assert meta["kinetic"] == pytest.approx(pin["ke"], rel=1e-8)
    assert meta["kinetic"] / 3 == pytest.approx(pin["temp"], rel=1e-8)
    assert meta["thermostat_energy"] == pytest.approx(pin["work"], rel=1e-8)
    assert meta["conserved"] == pytest.approx(pin["pe"] + pin["ke"] + pin["work"], rel=1e-8)
    v = np.reshape(pin["v"], (3, 3))
    tensor = v.T @ v
    voigt = tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    np.testing.assert_allclose(meta["stress_kinetic"], voigt, rtol=1e-8, atol=0)


@pytest.fixture
def free_md():
    md = atv.md.MD(device="cpu", units="lj")
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    return md


@pytest.mark.parametrize("target,factor,work", [(4.0, 2.0, -9.0), (0.25, 0.5, 2.25)])
def test_unclipped_multiplier(free_md, target, factor, work):
    # Same deck with epsilon=0 and fix bath all temp/berendsen T T 0.002.
    frame = bath_frame(interacting=True)
    md = free_md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    md.set_thermostat(atv.md.thermostat.Berendsen(target, 0.002, 0.002))
    md.run(frame, 1)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    for axis in "xyz":
        np.testing.assert_allclose(np.asarray(atoms["v" + axis])[order], [factor, -factor, 0], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(atoms["f" + axis], 0, atol=1e-10)
    assert frame.meta["energy"] == pytest.approx(0, abs=1e-10)
    assert frame.meta["thermostat_energy"] == pytest.approx(work, rel=1e-8)
    assert frame.meta["kinetic"] == pytest.approx(3 * target, rel=1e-8)


def test_implicit_span_and_heat_belong_to_one_trajectory(free_md):
    # With no forces and dt = tau each step reaches the target exactly (Eq. 11).
    md = free_md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    md.set_thermostat(atv.md.thermostat.Berendsen(4.0, 0.002, 0.002, T_stop=0.25))
    for length in (4, 1):
        frame = bath_frame(interacting=True)
        md.run(frame, 0)
        assert frame.meta["thermostat_energy"] == 0.0
        assert frame.meta["conserved"] == pytest.approx(3.0)
        for count in (length, 0, 1):
            md.run(frame, count)
            assert frame.meta["kinetic"] == pytest.approx(0.75, rel=1e-8)
            assert frame.meta["thermostat_energy"] == pytest.approx(2.25, rel=1e-8)
            assert frame.meta["conserved"] == pytest.approx(3.0, rel=1e-8)


def test_parameters_are_read_only():
    bath = atv.md.thermostat.Berendsen(T_start=1.0, tau=0.2, dt=0.002)
    assert (bath.T_start, bath.T_stop, bath.tau, bath.dt) == (1.0, 1.0, 0.2, 0.002)
    with pytest.raises(AttributeError):
        bath.tau = 1.0
    with pytest.raises(ValueError, match="targets"):
        atv.md.thermostat.Berendsen(1.0, 0.2, 0.002, T_stop=0.0)


def test_device_mismatch_keeps_the_slot_free(monkeypatch):
    md = atv.md.MD(device="cpu", units="lj")
    bath = atv.md.thermostat.Berendsen(1.0, 0.2, 0.002)
    with monkeypatch.context() as patch:
        patch.setattr(md, "_device", "cuda")
        with pytest.raises(ValueError, match="Berendsen requires"):
            md.set_thermostat(bath)
    md.set_thermostat(bath)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "other",
    [
        atv.md.thermostat.Berendsen(1.0, 0.2, 0.002),
        atv.md.thermostat.TempRescale(1, 1.0, 1.0, 0.0, 0.5),
        atv.md.thermostat.Langevin(1.0, 1.0, 0.2, 0.002, 42),
        atv.md.thermostat.NoseHoover(1.0, 0.2, 0.002),
        atv.md.thermostat.CSVR(1.0, 0.2, 0.002, 42),
    ],
)
def test_whole_bath_is_exclusive(first, other):
    md = atv.md.MD(device="cpu", units="lj")
    bath = atv.md.thermostat.Berendsen(1.0, 0.2, 0.002)
    md.set_thermostat(bath if first else other)
    with pytest.raises(ValueError, match="Berendsen"):
        md.set_thermostat(other if first else bath)


@pytest.mark.parametrize("bath_first", [True, False])
@pytest.mark.parametrize("gamma", [0.0, 0.01])
def test_dpd_requires_zero_friction_with_berendsen(bath_first, gamma):
    md = atv.md.MD(device="cpu", units="lj")
    bath = atv.md.thermostat.Berendsen(1.0, 0.2, 0.002)
    pair = atv.potentials.pair.Dpd(25.0, gamma, 1.0, 2.5, 0.002)
    if bath_first:
        md.set_thermostat(bath)
        register, component = md.set_evaluator, pair
    else:
        md.set_evaluator(pair)
        register, component = md.set_thermostat, bath
    if gamma > 0:
        with pytest.raises(ValueError, match=r"Berendsen.*DPD"):
            register(component)
    else:
        register(component)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("tau", [0.0, 0.2])
def test_nph_accepts_external_bath_and_npt_rejects_it(first, tau):
    md = atv.md.MD(device="cpu", units="lj")
    integrator = atv.md.integrator.NoseHooverNH(1.0, tau, 0.0, 0.5, 0.002)
    bath = atv.md.thermostat.Berendsen(1.0, 0.2, 0.002)
    install = [(md.set_thermostat, bath), (md.set_integrator, integrator)]
    if not first:
        install.reverse()
    (a, x), (b, y) = install
    a(x)
    if tau:
        with pytest.raises(ValueError, match="thermostat"):
            b(y)
    else:
        b(y)


def test_nph_conserved_excludes_bath_work(free_md):
    # Motion is along y only. At zero x pressure the x barostat stays at
    # rest, so its extended Hamiltonian reduces to K. Eq. 11 with dt = tau
    # doubles all velocities, taking K from 3 to 12 in one step.
    frame = bath_frame(interacting=True, rigid=True)
    nph = atv.md.integrator.NoseHooverNH(1.0, 0.0, 0.0, 0.5, 0.002, mpchain=0, couple_axis=(True, False, False))
    md = free_md.set_integrator(nph)
    md.set_thermostat(atv.md.thermostat.Berendsen(4.0, 0.002, 0.002))
    md.run(frame, 1)
    assert frame.meta["kinetic"] == pytest.approx(12.0, rel=1e-12)
    assert frame.meta["thermostat_energy"] == pytest.approx(-9.0, rel=1e-12)
    assert frame.meta["conserved"] == pytest.approx(12.0, rel=1e-12)


def test_disjoint_csvr_groups_can_still_share_the_driver():
    md = atv.md.MD(device="cpu", units="lj")
    for i in (1, 2):
        md.set_thermostat(atv.md.thermostat.CSVR(1.0, 0.2, 0.002, i, types=[i], bias="com"))
