"""Public construction and borrowed evaluator registration."""

import atomiverse as atv
import pytest
from atomiverse.potentials.pair import MieCut


def test_mie_cut_registration():
    assert atv.potentials.pair.MieCut is MieCut
    pair = MieCut({(0, 0): [1, 1, 12, 6], (1, 1): [2, 1, 11, 5, 4]}, 3)
    assert pair.cutoff == 4
    atv.md.MD(device="cpu", units="lj").set_evaluator(pair)
    atv.Evaluate(device="cpu", units="lj").set_evaluator(MieCut(1, 1, 12, 6, 3))


def test_mie_cut_rejects_unknown_mixing():
    with pytest.raises(ValueError, match="mix"):
        MieCut({(0, 0): [1, 1, 12, 6]}, 3, mix="other")


def test_mie_cut_rejects_nonfinite_shell_weight():
    with pytest.raises(ValueError, match="special weights"):
        MieCut({(0, 0): [1, 1, 12, 6]}, 3, special=(0.25, float("nan"), 0.75))
