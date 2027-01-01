"""Registration and ownership contracts; no scientific solve is run."""

import sys

import atomiverse as atv
import pytest
from _domains import needs

#: Constructor arguments per Gaussian method; the identity is mandatory.
_MEAN_FIELD_ARGS = {
    "RHF": {"basis": "STO-3G"},
    "UHF": {"basis": "STO-3G", "n_alpha": 1, "n_beta": 1},
    "RKS": {"basis": "STO-3G", "xc": "PBE"},
    "UKS": {"basis": "STO-3G", "n_alpha": 1, "n_beta": 1},
}


@pytest.mark.parametrize("workflow", ["md", "minimize"])
@pytest.mark.parametrize("method", sorted(_MEAN_FIELD_ARGS))
@needs("ATV_BUILD_MD", "ATV_BUILD_MINIMIZER", "ATV_BUILD_HF")
def test_mean_field_node_registration_keeps_owner(workflow, method):
    driver = atv.md.MD(dt=0.25) if workflow == "md" else atv.minimizer.Minimize()
    if workflow == "minimize":
        driver.set_optimizer(atv.minimizer.LBFGS())
    evaluator = getattr(atv.scf, method)(**_MEAN_FIELD_ARGS[method])
    before = sys.getrefcount(evaluator)
    driver.set_evaluator(evaluator)
    assert sys.getrefcount(evaluator) > before
    del evaluator
    driver.build()


@pytest.mark.parametrize("workflow", ["md", "minimize", "evaluate"])
@needs("ATV_BUILD_MD", "ATV_BUILD_MINIMIZER", "ATV_BUILD_SEMIEMPIRICAL")
@pytest.mark.parametrize("method, table", [("DFTB2", "mio"), ("DFTB3", "threeob")])
def test_dftb_component_registration_keeps_owner(workflow, method, table):
    drivers = {"md": lambda: atv.md.MD(dt=0.25), "minimize": atv.minimizer.Minimize, "evaluate": atv.Evaluate}
    driver = drivers[workflow]()
    if workflow == "minimize":
        driver.set_optimizer(atv.minimizer.LBFGS())
    evaluator = getattr(atv.semiempirical, method)(getattr(atv.semiempirical.DftbSkSet, table))
    before = sys.getrefcount(evaluator)
    driver.set_evaluator(evaluator)
    assert sys.getrefcount(evaluator) > before
    del evaluator
    driver.build()
