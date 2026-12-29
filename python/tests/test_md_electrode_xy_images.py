"""Finite lateral image sums for two neutral Gaussian electrodes."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
import atomiverse as atv
from test_md_electrode_charge import cell

# Reed, Lanning & Madden, JCP 126, 084704 (2007). Two sites 4 Å apart along z,
# no ions, 6 Å square lattice. Sum k erf(beta*r)/r including the self limit,
# beta = 1/hypot(1/eta_i, 1/eta_j), k = 8.9875517923e9 * 1.602176634e-9.
# Squared lateral radii in units of 36 Å² have multiplicities 0:1 (R=0),
# then 1:4, 2:4 (R=1), then 4:4, 5:8, 8:4 (R=2). D = A11 + A22 - 2*A12.
# 1/D [e/V] for eta = (0.35, 0.65) Å⁻¹ and 0.05*D [V] for two 0.35 Å⁻¹ sites.
SLOPES = (0.2051402787063437, 0.11039397217951742, 0.09571363418533363)
VOLTAGES = (0.10027614447868034, 0.2998861284626777, 0.3693520363374866)


def _plate_frame(with_ion=False):
    positions = [(3.0, 3.0, 18.0), (3.0, 3.0, 22.0)]
    if with_ion:
        frame = cell([1, 2, 3], [0.0, 0.0, 1.0])
        positions.append((4.0, 5.0, 19.0))
    else:
        frame = cell([1, 2], [0.0, 0.0])
    for axis, values in zip("xyz", zip(*positions, strict=True), strict=True):
        frame["atoms"].insert(axis, np.array(values))
    frame.box = molpy.Box.from_lengths_tilts([6, 8 if with_ion else 6, 40], [0, 0, 0])
    return frame


def _solve(bo, *, with_ion=False):
    frame = _plate_frame(with_ion)
    sim = atv.md.MD(units="metal")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.1))
    sim.set_evaluator(atv.md.FixEfield(0, 0, 0))
    sim.set_observer(bo)
    sim.run(frame, 0)
    return frame["atoms"]["charge"]


@pytest.mark.parametrize("images, slope", tuple(enumerate(SLOPES)))
@pytest.mark.parametrize("lo, hi", [(0, 1), (-1, 1), (1, 0), (2, 3), (1, 1)])
def test_charge_at_fixed_potential(images, slope, lo, hi):
    bo = atv.md.ConstPotBO(0.35)
    bo.set_xy_image_range(range=images)
    bo.add_electrode(1, lo)
    bo.add_electrode(2, hi, 0.65)
    charges = _solve(bo)

    bias = hi - lo
    q = slope * bias
    expected = [-q, q, bias, slope if bias else 0.0]
    actual = [bo.total_charge(0), bo.total_charge(1), bo.delta_psi, bo.capacitance]
    rel, absolute = (1e-8, 0) if bias else (0, 1e-12)
    assert actual == pytest.approx(expected, rel=rel, abs=absolute)
    assert charges == pytest.approx([-q, q], rel=rel, abs=absolute)
    assert bo.neutrality_residual == pytest.approx(0, rel=0, abs=1e-12)


def test_charge_includes_off_axis_ion_images():
    bo = atv.md.ConstPotBO(0.35)
    bo.set_xy_image_range(1)
    bo.add_electrode(1, 0.0)
    bo.add_electrode(2, 1.0, 0.65)
    charges = _solve(bo, with_ion=True)

    # Reed et al. as above, 6 × 8 Å cell. The +1 e point ion contributes
    # b_i = k sum erf(eta_i*r)/r over (1+6n, 2+8m, z_i-19), n,m = -1,0,1.
    # Q2 = (1 V + b1 - b2)/D, with b1 - b2 = 1.617753950863303 V.
    q = 0.3316964637317989
    assert charges == pytest.approx([-q, q, 1.0], rel=1e-8, abs=0)


@pytest.mark.parametrize("images, voltage", tuple(enumerate(VOLTAGES)))
def test_voltage_at_fixed_charge(images, voltage):
    bo = atv.md.ConstPotBO(0.35)
    bo.set_xy_image_range(images)
    bo.add_electrode_charge(1, -0.05)
    bo.add_electrode_charge(2, 0.05)
    charges = _solve(bo)
    assert charges == pytest.approx([-0.05, 0.05], rel=1e-8, abs=0)
    assert [bo.total_charge(0), bo.total_charge(1)] == pytest.approx([-0.05, 0.05], rel=1e-8, abs=0)
    assert bo.delta_psi == pytest.approx(voltage, rel=1e-8, abs=0)
    assert bo.neutrality_residual == pytest.approx(0, rel=0, abs=1e-12)


@pytest.mark.parametrize("initial", [0, 1, 2])
@pytest.mark.parametrize("steps", [0, 1])
def test_set_xy_image_range_refreshes_charge_and_first_kick(initial, steps):
    frame = _plate_frame()
    bo = atv.md.ConstPotBO(0.35)
    bo.add_electrode(1, 0.0)
    bo.add_electrode(2, 1.0, 0.65)
    bo.set_xy_image_range(initial)
    dt, field = 0.001, 0.1
    sim = atv.md.MD(units="metal")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(dt))
    sim.set_evaluator(atv.md.FixEfield(field, 0, 0))
    sim.set_observer(bo)
    sim.run(frame, 0)
    assert bo.total_charge(1) == pytest.approx(SLOPES[initial], rel=1e-8, abs=0)

    bo.set_xy_image_range(1)
    sim.run(frame, steps)
    q = SLOPES[1]
    assert bo.total_charge(1) == pytest.approx(q, rel=1e-8, abs=0)
    assert frame["atoms"]["charge"] == pytest.approx([-q, q], rel=1e-8, abs=0)
    # Verlet drift from rest, mass 1 u. Convert eV/(Å u) to Å/ps² in metal units.
    ftm2v = 1.602176634e-19 * 6.02214076e23 / 10
    dx = 0.5 * (steps * dt) ** 2 * q * field * ftm2v
    assert frame["atoms"]["x"] == pytest.approx([3 - dx, 3 + dx], rel=0, abs=1e-12)


def test_set_xy_image_range():
    bo = atv.md.ConstPotBO(0.35)
    assert bo.xy_image_range == 0
    for images in (1, 2):
        bo.set_xy_image_range(images)
        assert bo.xy_image_range == images
    with pytest.raises(AttributeError):
        bo.xy_image_range = 1
    with pytest.raises(ValueError, match="xy_image_range"):
        bo.set_xy_image_range(-1)
    assert bo.xy_image_range == 2
    bo.set_xy_image_range(0)
    assert bo.xy_image_range == 0


def test_set_xy_image_range_rejects_explicit_images_for_slab():
    bo = atv.md.ConstPotBO(1, 0.4, 9, 1e-16)
    bo.set_xy_image_range(0)
    with pytest.raises(ValueError, match="slab"):
        bo.set_xy_image_range(1)
    assert bo.xy_image_range == 0
