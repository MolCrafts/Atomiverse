"""Finite lateral image sums for two neutral Gaussian electrodes."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
import atomiverse as atv
from test_md_electrode_response import cell

# Reed, Lanning & Madden, JCP 126, 084704 (2007). Two sites 4 Å apart along z,
# no ions, 6 Å square lattice. Sum k erf(beta*r)/r including the self limit,
# beta = 1/hypot(1/eta_i, 1/eta_j), k = 8.9875517923e9 * 1.602176634e-9.
# Squared lateral radii in units of 36 Å² have multiplicities 0:1 (R=0),
# then 1:4, 2:4 (R=1), then 4:4, 5:8, 8:4 (R=2). D = A11 + A22 - 2*A12.
# 1/D [e/V] for eta = (0.35, 0.65) Å⁻¹ and 0.05*D [V] for two 0.35 Å⁻¹ sites.
SLOPES = (0.2051402787063437, 0.11039397217951742, 0.09571363418533363)
VOLTAGES = (0.10027614447868034, 0.2998861284626777, 0.3693520363374866)


def _solve(bo):
    frame = cell()
    for axis in "xy":
        frame["atoms"].insert(axis, np.full(2, 3.0))
    frame.box = molpy.Box.from_lengths_tilts([6, 6, 40], [0, 0, 0])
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
