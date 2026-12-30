"""Static Thomas–Fermi screening of Gaussian electrodes."""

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
_UNIFORM = (0.060427456772864596, 0.030213728386432298, (-0.03937356632950291, 0.08148134721622631))


@pytest.mark.parametrize("neutral", [True, False])
@pytest.mark.parametrize(
    "screening, reference",
    [
        ((0.75, [10.0, 25.0]), _UNEQUAL),
        ((0.75, 0.0625), _UNIFORM),
    ],
)
def test_run_vacuum_capacitor(screening, reference, neutral):
    frame = cell()
    atoms = frame["atoms"]
    atoms.insert("tag", np.array([42, 17], dtype=np.int32))

    bo = atv.md.ConstPotBO(1.2)
    bo.add_electrode(1, -0.5)
    bo.add_electrode(2, 1.5)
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
        *((bad, [10, 25], "l_tf") for bad in (-1, np.nan)),
        *((0.75, bad, "site_density") for bad in (0, np.inf)),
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


@pytest.mark.parametrize("volumes", [[10], [10, 0], [10, np.nan]])
def test_run_rejects_bad_electrode_volumes(volumes):
    bo = atv.md.ConstPotBO(1.2)
    bo.add_electrode(1, -0.5)
    bo.add_electrode(2, 1.5)
    bo.set_thomas_fermi(0.75, volumes)
    sim = _driver(bo)
    with pytest.raises(ValueError, match="site_volume"):
        sim.run(cell(), 0)
