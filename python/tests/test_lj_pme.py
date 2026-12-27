"""Local dispersion PPPM registration and native argument validation."""

import atomiverse as av
import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_KSPACE")

from atomiverse import longrange


def _frame(typed=True):
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    f.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    for key, value in zip("xyz", [3.4, 2.2, 2.1]):
        atoms.insert(key, np.array([2.0, value]))
        atoms.insert("v" + key, np.zeros(2))
    atoms.insert("mass", np.ones(2))
    if typed:
        atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
    f["atoms"] = atoms
    return f


ROWS = [av.LJTypeCoeff(0, 0, 1, 1), av.LJTypeCoeff(1, 1, 2, 1.25)]


def _pair(rows=ROWS, **kwargs):
    return av.PairLJPME(rows, 4, 0.67, (12, 12, 12), **kwargs)


def _energy(pair):
    f = _frame()
    driver = av.Evaluate(units="lj").set_neighbor(av.NeighborList(4, 0.3))
    driver.set_evaluator(pair).run(f)
    return f.meta["energy"]


def test_exports_follow_kspace():
    for name in ("LJMix", "LJPart", "PairLJPME"):
        assert name in av.__all__ and name in longrange.__all__
        assert getattr(av, name) is getattr(longrange, name)


def test_set_evaluator_defaults_and_split():
    full = _energy(_pair())
    assert full == pytest.approx(
        _energy(
            _pair(
                order=5, mix=av.LJMix.geometric, part=av.LJPart.full, special=(1, 1, 1)
            )
        ),
        abs=1e-12,
    )
    real = _energy(_pair(part=av.LJPart.real))
    reciprocal = _energy(_pair(part=av.LJPart.reciprocal))
    assert real != 0 and reciprocal != 0
    assert full == pytest.approx(real + reciprocal, abs=1e-12)


def test_set_evaluator_cross_overrides_both_rules():
    rows = ROWS + [av.LJTypeCoeff(1, 0, 0.6, 1.2)]
    assert _energy(_pair()) != pytest.approx(_energy(_pair(mix=av.LJMix.arithmetic)))
    assert _energy(_pair(rows)) == pytest.approx(
        _energy(_pair(rows, mix=av.LJMix.arithmetic)), abs=1e-12
    )


@needs("ATV_BUILD_MD")
def test_set_evaluator_independent_drivers_without_charge():
    pair = _pair()
    md = av.MD(units="lj", dt=1e-5).set_neighbor(av.NeighborList(4, 0.3))
    md.set_evaluator(pair).set_thermo(1)
    f = _frame()
    md.run(f, 0)
    assert f.meta["energy"] == pytest.approx(_energy(pair), abs=1e-12)
    md.run(f, 1)
    assert np.isfinite(f.meta["energy"])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"order": 8}, "order"),
        ({"special": (0, 0, 1.1)}, "special"),
        ({"rows": [av.LJTypeCoeff(0, 0, 1, 1, 3)]}, "common cutoff"),
    ],
)
def test_set_evaluator_rejects_invalid_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        av.Evaluate().set_evaluator(_pair(**kwargs))


def test_set_evaluator_rejects_short_mesh():
    with pytest.raises(ValueError, match="mesh"):
        av.Evaluate().set_evaluator(av.PairLJPME(ROWS, 4, 0.67, (4, 12, 12)))


def test_run_requires_types_and_diagonals():
    with pytest.raises(RuntimeError, match="type"):
        av.Evaluate(units="lj").set_neighbor(av.NeighborList(4, 0.3)).set_evaluator(
            _pair()
        ).run(_frame(False))
    with pytest.raises(ValueError, match="diagonal"):
        _energy(_pair(ROWS[:1]))


def test_run_requires_neighbors():
    with pytest.raises(RuntimeError, match="[Nn]eighbor"):
        av.Evaluate(units="lj").set_evaluator(_pair()).run(_frame())
