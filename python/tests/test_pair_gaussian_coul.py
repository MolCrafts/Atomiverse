"""Fixed-charge Gaussian Coulomb registration in Evaluate."""

import sys

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp


def _frame(types=(0,), missing=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    atoms.insert("x", np.arange(1, len(types) + 1, dtype=np.float64))
    for key in ("y", "z", "mass", "charge"):
        if missing != key:
            atoms.insert(key, np.ones(len(types)))
    if missing != "type_id":
        atoms.insert("type_id", np.array(types, dtype=np.uint32))
    frame["atoms"] = atoms
    return frame


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaEvaluate") else ["cpu"])
def driver(request):
    return atv.Evaluate(device=request.param, units="metal").set_neighbor(
        atv.neighbor.NeighborList(3.0, 0.3)
    )


@pytest.mark.parametrize("cutoff, widths", [(0, []), (3, [np.nan]), (3, [np.inf])])
def test_constructor_rejects_invalid_parameters(cutoff, widths):
    with pytest.raises(ValueError, match="cutoff|finite"):
        atv.potentials.pair.GaussianCoul(cutoff=cutoff, eta_by_type=widths)


def test_set_evaluator_copies_parameters_and_includes_self_by_default(driver):
    term = atv.potentials.pair.GaussianCoul(3, [0.8])
    refs = sys.getrefcount(term)
    driver.set_evaluator(term)
    assert sys.getrefcount(term) == refs
    del term
    frame = _frame()
    driver.run(frame)
    assert frame.meta["energy"] == frame.meta["energy_pair"] > 0


@pytest.mark.parametrize("missing", ["charge", "type_id"])
def test_run_requires_charge_and_type(driver, missing):
    driver.set_evaluator(atv.potentials.pair.GaussianCoul(3, []))
    with pytest.raises(
        RuntimeError, match="charge column" if missing == "charge" else "type"
    ):
        driver.run(_frame(missing=missing))


def test_run_empty_table_accepts_all_types_as_points(driver):
    term = atv.potentials.pair.GaussianCoul(3, [])
    assert term.cutoff == 3 and term.include_self and term.eta_by_type == []
    frame = _frame((2, 7))
    driver.set_evaluator(term).run(frame)
    assert frame.meta["energy"] > 0


@pytest.mark.parametrize("types", [(0, 1), (1,)])
def test_run_rejects_uncovered_type_even_without_self(driver, types):
    driver.set_evaluator(atv.potentials.pair.GaussianCoul(3, [0.8], include_self=False))
    message = (
        "provide a width for atom type 1"
        if driver.device == "cuda"
        else "atom type 1 has no Gaussian width"
    )
    with pytest.raises(IndexError, match=message):
        driver.run(_frame(types))


def test_run_nonpositive_widths_have_no_self_energy(driver):
    frame = _frame((0, 1))
    driver.set_evaluator(atv.potentials.pair.GaussianCoul(3, [-1, 0])).run(frame)
    assert frame.meta["energy_pair"] == pytest.approx(14.39964547848788)


if hasattr(_cpp, "_CudaEvaluate") and _cpp._cuda_precision != "double":

    @pytest.mark.parametrize("width", [1e-60, 1e60])
    def test_set_evaluator_rejects_unrepresentable_width(width):
        with pytest.raises(ValueError, match="representable"):
            atv.Evaluate(device="cuda").set_evaluator(atv.potentials.pair.GaussianCoul(3, [width]))
