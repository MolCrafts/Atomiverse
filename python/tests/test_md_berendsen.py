"""Berendsen velocity scaling through MD, its ramp, and its place among the baths.

The ramp pins are LAMMPS 2025-07-22, units lj, periodic 12-cube and the
bath_frame atoms: shifted lj/cut 2.5, epsilon=sigma=1, skin 0.3, timestep
0.002, fix nve, fix bath all temp/berendsen 2 0.25 0.02. Run 6 start 0
stop 6, thermo_modify norm no, thermo pe/ke and extract_fix bath.
"""

import atomiverse as atv
import pytest
from _bath import bath_frame
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")


def test_shifted_lj_ramp_in_chunks():
    frame = bath_frame(interacting=True)
    md = atv.md.MD(device="cpu", units="lj")
    # Verlet must override the bath's constructor timestep.
    md.set_thermostat(atv.md.thermostat.Berendsen(2.0, 0.02, 0.001, T_stop=0.25))
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    md.set_run_span(0, 6)
    for n in (0, 1, 2, 3):
        md.run(frame, n)
    pe, ke, work = -1.35087098279804, 2.9115283992707672, 0.1820286159871782
    meta = frame.meta
    assert meta["energy"] == pytest.approx(pe, rel=1e-8)
    assert meta["kinetic"] == pytest.approx(ke, rel=1e-8)
    assert meta["thermostat_energy"] == pytest.approx(work, rel=1e-8)
    assert meta["conserved"] == pytest.approx(pe + ke + work, rel=1e-8)


@pytest.fixture
def free_md():
    md = atv.md.MD(device="cpu", units="lj")
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    return md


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
