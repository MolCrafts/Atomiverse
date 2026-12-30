"""Sampler rows for the ensemble regression."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import pytest
from catalog import Case

pytest.register_assert_rewrite(f"{__name__}.monte_carlo")


@dataclass(frozen=True)
class Sampler(Case):
    name: str
    samples: Callable[[], Iterator[float]]
    mean: float
    variance: float | None  # None: not known
    needs: tuple[str, ...]
    length: int = 250  # samples in a block


_MC, _MD, _PATH = "ATV_BUILD_MC", "ATV_BUILD_MD", "ATV_BUILD_PATH"
