"""Public Evaluate ownership and mechanical region import."""

import gc

import molpy
import numpy as np
import pytest

import atomiverse as av
from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(
    not extension_available() or not hasattr(_cpp, "QmmmMechanical"),
    reason="requires the mechanical RHF binding",
)


def helium(mask):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, values in dict(
        x=[0.0, 3.0], y=[0.0, 0.0], z=[0.0, 0.0], charge=[0.2, -0.2]
    ).items():
        atoms.insert(key, np.array(values))
    atoms.insert("atomic_number", np.array([2, 2], np.uint32))
    atoms.insert("type_id", np.array([1, 1], np.uint32))
    if mask is not None:
        atoms.insert("qm", np.array(mask))
    frame["atoms"] = atoms
    return frame


def test_evaluate_retains_method_and_coupling():
    frame = helium(np.array([1, 0], np.uint32))
    coupling = av.QmmmMechanical([av.LJTypeCoeff(1, 1, 0.001, 2.0)], 5.0)
    coupling.set_engine(av.RHF("STO-3G"))
    driver = av.Evaluate(units="metal").set_evaluator(coupling)
    gc.collect()
    driver.run(frame)
    assert coupling.last_n_links() == 0
    assert coupling.last_coul_energy() < 0
    total = coupling.last_mm_energy() + coupling.last_qm_energy()
    del coupling
    gc.collect()
    driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(total)


@pytest.mark.parametrize(
    "mask", [None, np.array([0, 0], np.uint32), np.array([2, 0], np.uint32), [1.0, 0.0]]
)
def test_evaluate_rejects_invalid_mask(mask):
    coupling = av.QmmmMechanical([], 5.0)
    coupling.set_engine(av.RHF("STO-3G"))
    with pytest.raises(RuntimeError, match="qm|Qm|dtype"):
        av.Evaluate(units="metal").set_evaluator(coupling).run(helium(mask))


def test_other_evaluations_keep_strict_schema():
    with pytest.raises(RuntimeError, match="unsupported column 'atoms.qm'"):
        av.Evaluate(units="metal").set_evaluator(av.RHF("STO-3G")).run(
            helium(np.array([1, 0], np.uint32))
        )
