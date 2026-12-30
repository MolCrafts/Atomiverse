"""Public Gaussian slab registration, diagnostics and Frame write-back."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
import atomiverse as atv
from atomiverse.md import MD, ConstPotBO
from atomiverse.md.integrator import VelocityVerlet
from test_md_electrode_response import cell


@pytest.mark.parametrize("split", [(0, 5, 0.1), (0.3, -1, 0.1), (0.3, 5, 1)])
def test_constructor_rejects_invalid_split(split):
    with pytest.raises(ValueError, match="alpha"):
        ConstPotBO(1, *split)


def test_set_neutrality_requires_neutral_slab():
    bo = ConstPotBO(1, 0.25, 15, 1e-18)
    bo.add_electrode(1, 0)
    assert bo.neutrality == "system"
    with pytest.raises(ValueError, match="neutrality"):
        bo.set_neutrality("electrodes")


def test_run_keeps_diagnostics_after_driver_release():
    frame = cell()
    bo = ConstPotBO(eta=1, alpha=0.25, cutoff=15, accuracy=1e-18)
    bo.add_electrode(1, 0)
    bo.add_electrode(2, 1, 1.5)
    sim = MD(units="metal").set_integrator(VelocityVerlet(0.001))
    sim.set_observer(bo)
    with pytest.raises(ValueError, match="already attached"):
        MD(units="metal").set_observer(bo)
    sim.run(frame, 0)
    del sim
    gc.collect()
    q = np.asarray(frame["atoms"]["charge"])
    assert q[0] < 0 < q[1]
    matrix = np.reshape(bo.last_matrix, (2, 2))
    np.testing.assert_allclose(matrix @ q, np.array([0, 1]) + bo.potential_offset, atol=1e-12, rtol=0)
    assert bo.constrained_residual < 1e-12
    assert frame.meta["energy"] == pytest.approx(q @ matrix @ q / 2, rel=1e-12)


def test_set_thomas_fermi_replaces_source():
    bo = atv.md.ConstPotBO(1.3, 0.5, 10, 1e-20)
    bo.set_thomas_fermi(l_tf=0.5, site_density=1 / 16)
    assert bo.site_density == 1 / 16
    assert bo.site_volume == []
    bo.set_thomas_fermi(l_tf=1.25, site_volume=[12, 24])
    assert bo.l_tf == 1.25
    assert bo.site_volume == [12, 24]
    assert bo.site_density == 0
    for name in ("l_tf", "site_density", "site_volume"):
        with pytest.raises(AttributeError):
            setattr(bo, name, getattr(bo, name))


# Parry, Surf. Sci. 49, 433 (1975), corrected 54, 195 (1976), split β=(η₁⁻²+η₂⁻²)⁻¹/²
# for each pair, |nx|, |ny| <= 40 and finite zero mode. Scalfi et al., JCP 153,
# 174704 (2020) add 4π k_e l²/V to each diagonal. k_e = 8.9875517923e9 * 1.602176634e-9.
# Metal units, box and sites below. D=A11+A22−2A12, q=1.5/D, U=Dq²/2,
# offset=(A12−A11)q+0.75. Reversing the bias reverses q and offset.
@pytest.mark.parametrize("sign", [1, -1, 0])
@pytest.mark.parametrize(
    "length,source",
    [
        (None, None),
        (0, "unequal"),
        *[(l_tf, mode) for l_tf in (0.5, 1.25) for mode in ("unequal", "uniform", "density")],
    ],
)
def test_run_screened_slab(sign, length, source):
    # A11, A22, offset. The two volume choices have the same sum of inverse volumes.
    a11, a22, offset = {
        (0, True): (6.303623029660754, 12.048250433820918, 0.10844852451944209),
        (0.5, True): (10.073441400453671, 13.933159619217378, 0.0637857749767643),
        (0.5, False): (9.130986807755441, 14.875614211915606, 0.09493581918642835),
        (1.25, True): (29.86498784711648, 23.82893284254878, -0.06030402390202705),
        (1.25, False): (23.974646642752553, 29.719274046912716, 0.05739247704445405),
    }[length or 0, source in (None, "unequal")]
    q, energy, capacitance = {
        0: (0.037756504256796636, 0.028317378192597477, 0.025171002837864425),
        0.5: (0.033052037149590326, 0.02478902786219274, 0.022034691433060218),
        1.25: (0.01998127050081312, 0.014985952875609838, 0.013320847000542079),
    }[length or 0]
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.from_lengths_tilts([6, 7, 25], [0, 0, 0])
    atoms = molpy.Block()
    atoms.insert("tag", np.array([2, 1], dtype=np.int32))
    atoms.insert("type_id", np.array([2, 1], dtype=np.uint32))
    atoms.insert("mass", np.ones(2))
    atoms.insert("charge", np.zeros(2))
    atoms.insert("x", np.ones(2))
    atoms.insert("y", np.full(2, 2.0))
    atoms.insert("z", np.array([8.0, 3.0]))
    frame["atoms"] = atoms
    bo = atv.md.ConstPotBO(1.3, 0.5, 10, 1e-20)
    bo.add_electrode(1, -0.75 * sign)
    bo.add_electrode(2, 0.75 * sign, 1.8)
    if source == "density":
        bo.set_thomas_fermi(l_tf=length, site_density=1 / 16)
    elif source is not None:
        bo.set_thomas_fermi(l_tf=length, site_volume=[24, 12] if source == "unequal" else [16, 16])
    sim = atv.md.MD(units="metal").set_integrator(VelocityVerlet(0.001))
    sim.set_observer(bo).run(frame, 0)

    charges = np.asarray(frame["atoms"]["charge"])
    a12 = -10.688190383920054
    np.testing.assert_allclose(bo.last_matrix, [a11, a12, a12, a22], rtol=1e-8, atol=0)
    observed = [
        *charges,
        bo.total_charge(0),
        bo.total_charge(1),
        frame.meta["energy"],
        bo.capacitance,
        bo.potential_offset,
    ]
    expected = [sign * q, -sign * q, -sign * q, sign * q, abs(sign) * energy, abs(sign) * capacitance, sign * offset]
    np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=0 if sign else 1e-12)
    np.testing.assert_allclose(bo.ion_potentials, [0, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose([charges.sum(), bo.neutrality_residual, bo.constrained_residual], 0, rtol=0, atol=1e-12)
