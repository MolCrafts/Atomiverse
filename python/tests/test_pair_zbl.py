import atomiverse as av
import pytest
from atomiverse.potentials.pair import ZBL


def test_zbl_registration():
    assert av.PairZBL is ZBL
    pair = ZBL(inner=1, outer=3)
    assert pair.cutoff == 3
    av.MD(device="cpu", units="metal").set_evaluator(pair)
    av.Evaluate(device="cpu", units="metal").set_evaluator(pair)


def test_zbl_rejects_reversed_switch():
    with pytest.raises(ValueError, match="inner"):
        ZBL(3, 1)
