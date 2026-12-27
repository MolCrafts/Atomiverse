"""Public SDK constructors and evaluator slots."""

import atomiverse as av
import pytest
from atomiverse.potentials.pair import SDK


def test_sdk_registration():
    assert av.PairSDK is SDK
    pair = SDK(
        {(0, 0): [1, 1], (1, 0): [1.2, 0.95, 4], (1, 1): [0.8, 1]},
        cutoff=3,
        shift=True,
        special=(0, 0.25, 0.75),
    )
    assert pair.cutoff == 4
    av.MD(device="cpu", units="lj").set_evaluator(pair)
    av.Evaluate(device="cpu", units="lj").set_evaluator(SDK(1, 1, 3))


def test_sdk_requires_explicit_cross_coefficients():
    with pytest.raises(ValueError, match="cross"):
        SDK({(0, 0): [1, 1], (1, 1): [2, 1]}, 3)
