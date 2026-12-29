"""Static Thomas–Fermi screening of Gaussian electrodes."""

import math

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from test_md_electrode_response import cell


def _driver(bo):
    sim = atv.md.MD(dt=0.001, units="metal")
    sim.set_observer(bo)
    sim.set_evaluator(atv.md.FixEfield(0, 0, 0))
    return sim


# Reed et al., JCP 126, 084704 (2007) and Scalfi et al., JCP 153, 174704 (2020).
# Python 3.12.3 math.erf, sqrt, pi. Metal units, r = 4 Å, eta = 1.2/Å, no images or ions.
# k = 8.9875517923e9 * 1.602176634e-19 / 1e-10, g = k erf(eta r / sqrt(2)) / r.
# a, b = k eta sqrt(2/pi) + 4 pi k l_tf² / v_i. At p = (-0.5, 1.5) V,
# Q = 2 / (a + b - 2g), C = Q/2. Free charges = (b p1 - g p2, a p2 - g p1)/(ab - g²).
_UNEQUAL = (0.05776287782321872, 0.02888143891160936, (-0.03452541716816228, 0.0909531803063766))
_EXCHANGED = (0.05776287782321872, 0.02888143891160936, (-0.04188282895569464, 0.06888094494377953))
_UNIFORM = (0.060427456772864596, 0.030213728386432298, (-0.03937356632950291, 0.08148134721622631))
_PERFECT = (0.09816239879335915, 0.04908119939667958, (-0.06940530030770414, 0.12691949727901414))


@pytest.mark.parametrize("neutral", [True, False])
@pytest.mark.parametrize(
    "screening, reverse, reference",
    [
        ((0.75, [10.0, 25.0]), False, _UNEQUAL),
        ((0.75, [25.0, 10.0]), True, _UNEQUAL),
        ((0.75, [25.0, 10.0]), False, _EXCHANGED),
        ((0.75, [16.0, 16.0]), False, _UNIFORM),
        ((0.75, 0.0625), False, _UNIFORM),
        ((0.0, [10.0, 25.0]), False, _PERFECT),
        ((0.0, 0.0625), False, _PERFECT),
        (None, False, _PERFECT),
    ],
)
def test_run_vacuum_capacitor(screening, reverse, reference, neutral):
    frame = cell()
    atoms = frame["atoms"]
    atoms.insert("tag", np.array([42, 17], dtype=np.int32))
    if reverse:
        for key in ("tag", "type_id", "z"):
            atoms.insert(key, np.asarray(atoms[key])[::-1].copy())

    bo = atv.md.ConstPotBO(1.2)
    bo.add_electrode(1, -0.5)
    bo.add_electrode(2, 1.5)
    if screening is not None:
        bo.set_thomas_fermi(*screening)
    if not neutral:
        bo.set_neutrality("none")
    _driver(bo).run(frame, 0)

    q, capacitance, free = reference
    expected = (-q, q) if neutral else free
    atoms = frame["atoms"]
    by_tag = dict(zip(atoms["tag"], atoms["charge"], strict=True))
    for group, tag in enumerate((42, 17)):
        assert by_tag[tag] == pytest.approx(expected[group], rel=1e-8, abs=0)
        assert bo.total_charge(group) == pytest.approx(expected[group], rel=1e-8, abs=0)
    if neutral:
        assert bo.neutrality_residual == pytest.approx(0, rel=0, abs=1e-12)
        assert bo.capacitance == pytest.approx(capacitance, rel=1e-8, abs=0)
    else:
        assert bo.neutrality_residual == pytest.approx(abs(sum(free)), rel=1e-8, abs=0)


def test_set_thomas_fermi_refreshes_charges_on_same_frame():
    frame = cell()
    bo = atv.md.ConstPotBO(1.2)
    bo.add_electrode(1, -0.5)
    bo.add_electrode(2, 1.5)
    # Without neutrality the individual charges distinguish exchanged volumes.
    bo.set_neutrality("none")
    sim = _driver(bo)
    sim.run(frame, 0)
    np.testing.assert_allclose(frame["atoms"]["charge"], _PERFECT[2], rtol=1e-8, atol=0)
    for length, source, reference in (
        (0.75, 0.0625, _UNIFORM),
        (0.75, [10.0, 25.0], _UNEQUAL),
        (0.75, [25.0, 10.0], _EXCHANGED),
        (0.0, 0.0, _PERFECT),
    ):
        bo.set_thomas_fermi(length, source)
        sim.run(frame, 0)
        np.testing.assert_allclose(frame["atoms"]["charge"], reference[2], rtol=1e-8, atol=0)


def test_set_thomas_fermi_uses_current_rows_on_same_frame():
    frame = cell()
    frame["atoms"].insert("tag", np.array([42, 17], dtype=np.int32))
    bo = atv.md.ConstPotBO(1.2)
    bo.add_electrode(1, -0.5)
    bo.add_electrode(2, 1.5)
    bo.set_neutrality("none")
    sim = _driver(bo)
    bo.set_thomas_fermi(0.75, site_volume=[10, 25])
    sim.run(frame, 0)
    np.testing.assert_allclose(frame["atoms"]["charge"], _UNEQUAL[2], rtol=1e-8, atol=0)

    atoms = frame["atoms"]
    for key in ("tag", "type_id", "z", "charge"):
        atoms.insert(key, np.asarray(atoms[key])[::-1].copy())
    bo.set_thomas_fermi(0.75, site_volume=[25, 10])
    sim.run(frame, 0)
    assert bo.site_volume == [25, 10]
    atoms = frame["atoms"]
    by_tag = dict(zip(atoms["tag"], atoms["charge"], strict=True))
    np.testing.assert_allclose([by_tag[42], by_tag[17]], _UNEQUAL[2], rtol=1e-8, atol=0)


def test_run_zero_bias():
    frame = cell()
    bo = atv.md.ConstPotBO(1.2)
    bo.add_electrode(1, 0)
    bo.add_electrode(2, 0)
    bo.set_thomas_fermi(l_tf=0.75, site_volume=[10, 25])
    _driver(bo).run(frame, 0)
    np.testing.assert_allclose(frame["atoms"]["charge"], 0, rtol=0, atol=1e-12)
    assert bo.capacitance == pytest.approx(0, rel=0, abs=1e-12)


def test_run_ignores_non_electrode_volume():
    frame = cell()
    bo = atv.md.ConstPotBO(1.2)
    bo.add_electrode(1, 1.5)
    bo.set_neutrality("none")
    bo.set_thomas_fermi(0.75, [10, 0])
    _driver(bo).run(frame, 0)
    # One screened Gaussian at 1.5 V and a neutral spectator, q = p / a.
    k = 8.9875517923e9 * 1.602176634e-19 / 1e-10
    a = k * (1.2 * math.sqrt(2 / math.pi) + 4 * math.pi * 0.75**2 / 10)
    assert bo.total_charge(0) == pytest.approx(1.5 / a, rel=1e-8, abs=0)
    assert frame["atoms"]["charge"][1] == pytest.approx(0, rel=0, abs=1e-12)


def test_set_thomas_fermi_replaces_source_and_returns_snapshots():
    bo = atv.md.ConstPotBO(1.2)
    bo.set_thomas_fermi(l_tf=0.75, site_density=0.0625)
    assert (bo.l_tf, bo.site_density, bo.site_volume) == (0.75, 0.0625, [])
    volumes = [10.0, 25.0]
    bo.set_thomas_fermi(l_tf=0.5, site_volume=volumes)
    volumes[0] = 1
    snapshot = bo.site_volume
    snapshot[1] = 2
    assert (bo.l_tf, bo.site_density, bo.site_volume) == (0.5, 0, [10, 25])
    for name in ("l_tf", "site_density", "site_volume"):
        with pytest.raises(AttributeError):
            setattr(bo, name, getattr(bo, name))
    bo.set_thomas_fermi(0.0, 0.0)
    assert (bo.l_tf, bo.site_density, bo.site_volume) == (0, 0, [])


@pytest.mark.parametrize(
    "length, source, message",
    [
        *((bad, source, "l_tf") for bad in (-1, np.inf, np.nan) for source in (0.0625, [10, 25])),
        *((0.75, bad, "site_density") for bad in (0, -1, np.nan, np.inf)),
        (0.75, [], "site_volume"),
    ],
)
def test_set_thomas_fermi_rejects_invalid_settings_without_mutation(length, source, message):
    bo = atv.md.ConstPotBO(1.2)
    bo.set_thomas_fermi(0.5, [10, 25])
    with pytest.raises(ValueError, match=message):
        bo.set_thomas_fermi(length, source)
    assert (bo.l_tf, bo.site_density, bo.site_volume) == (0.5, 0, [10, 25])


def test_set_thomas_fermi_rejects_both_sources():
    bo = atv.md.ConstPotBO(1.2)
    with pytest.raises(TypeError):
        bo.set_thomas_fermi(0.75, site_density=0.0625, site_volume=[10, 25])
    assert (bo.l_tf, bo.site_density, bo.site_volume) == (0, 0, [])


@pytest.mark.parametrize("source", [0.0625, [10, 25]])
def test_set_thomas_fermi_updates_slab_hardness_after_reordering(source):
    frame = cell()
    frame["atoms"].insert("tag", np.array([42, 17], dtype=np.int32))
    bo = atv.md.ConstPotBO(1.2, 0.25, 15, 1e-18)
    bo.add_electrode(1, -0.5)
    bo.add_electrode(2, 1.5)
    bo.set_thomas_fermi(0, source)
    sim = atv.md.MD(dt=0.001, units="metal")
    sim.set_observer(bo)
    sim.run(frame, 0)
    bare = np.asarray(bo.last_matrix).reshape(2, 2).copy()
    with pytest.raises(ValueError, match="l_tf"):
        bo.set_thomas_fermi(-0.75, source)
    assert bo.l_tf == 0

    atoms = frame["atoms"]
    for key in ("tag", "type_id", "z", "charge"):
        atoms.insert(key, np.asarray(atoms[key])[::-1].copy())
    bo.set_thomas_fermi(0.75, source)
    sim.run(frame, 0)
    # Scalfi et al. (2020), h_i = 4 pi k l_tf² / v_i. Input and matrix now both use tags 17, 42.
    k = 8.9875517923e9 * 1.602176634e-19 / 1e-10
    volumes = source if isinstance(source, list) else [1 / source] * 2
    expected = 4 * math.pi * k * 0.75**2 / np.array(volumes)
    delta = np.asarray(bo.last_matrix).reshape(2, 2) - bare
    np.testing.assert_allclose(delta, np.diag(expected), rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("volumes", [[10], [10, 0], [10, -1], [10, np.nan], [10, np.inf]])
def test_run_rejects_bad_electrode_volumes(volumes):
    bo = atv.md.ConstPotBO(1.2)
    bo.add_electrode(1, -0.5)
    bo.add_electrode(2, 1.5)
    bo.set_thomas_fermi(0.75, volumes)
    sim = _driver(bo)
    with pytest.raises(ValueError, match="site_volume"):
        sim.run(cell(), 0)
