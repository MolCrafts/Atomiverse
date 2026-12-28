"""Cartesian strings and elastic bands, plus replica exchange and path integrals with md."""

import math
import random

from ._binding import backend_type, has_domain, require_cpp, require_domain

require_domain(__name__, "path")

NEB = require_cpp().NEB
StringMethod = require_cpp().StringMethod
__all__ = ["NEB", "StringMethod"]

if has_domain("md"):
    HRemd = require_cpp().HRemd

    class Rest2(require_cpp().Rest2):
        """Fixed-temperature REST2 exchange in metal units.

        For run, pass the other slot Frames as replicas and one distinct positive
        lambda per slot, starting with the Frame supplied to run. The
        optional seed initializes the uniform draws for this ladder.
        """

        def __init__(self, *args, replicas=(), lambdas=(), seed=None, **kwargs):
            super().__init__(*args, **kwargs)
            self._replicas = tuple(replicas)
            self._lambdas = tuple(lambdas)
            if self._replicas or self._lambdas:
                if not self._replicas or len(self._lambdas) != len(self._replicas) + 1:
                    raise ValueError(
                        "Supply at least two slots and one lambda per slot"
                    )
                if not all(
                    math.isfinite(value) and value > 0 for value in self._lambdas
                ):
                    raise ValueError("REST2 requires positive finite lambdas")
                if len(set(self._lambdas)) != len(self._lambdas):
                    raise ValueError("REST2 requires distinct lambdas")
            self._rng = random.Random(seed)
            self._round = 0
            self._trace = ()

        @property
        def trace(self):
            """Last run as (round, left slot, right slot, draw, decision) tuples."""
            return self._trace

        def run(self, frame, n_exchanges, *, draws=None):
            """Attempt n_exchanges rounds and return decisions in proposal order.

            Adjacent pairs alternate even and odd starts across calls. Two
            slots exchange every round. Supply one draw per proposal for
            replay. A failed proposal leaves its entire round pending, including
            its random draws. Earlier completed rounds remain in the trace.
            """
            if not self._replicas:
                raise ValueError("REST2.run requires replicas and lambdas")
            if n_exchanges < 0:
                raise ValueError("n_exchanges must be nonnegative")
            slots = (frame, *self._replicas)
            if len(set(map(id, slots))) != len(slots):
                raise ValueError("REST2 requires distinct frames")
            if draws is not None:
                draws = tuple(draws)
                pairs = len(slots) // 2
                count = pairs * n_exchanges
                if len(slots) > 2 and len(slots) % 2 == 0:
                    count -= (n_exchanges + self._round % 2) // 2
                if len(draws) != count or not all(0 <= u < 1 for u in draws):
                    raise ValueError("Supply one draw in [0, 1) per proposal")
            trace = []
            for _ in range(n_exchanges):
                start = self._round % 2 if len(slots) > 2 else 0
                pairs = range(start, len(slots) - 1, 2)
                stop = start + 2 * len(pairs)
                state = self._rng.getstate() if draws is None else None
                try:
                    uniforms = (
                        tuple(self._rng.random() for _ in pairs)
                        if draws is None
                        else draws[len(trace) : len(trace) + len(pairs)]
                    )
                    decisions = self._attempt_round(
                        slots[start:stop], self._lambdas[start:stop], uniforms
                    )
                except Exception:
                    if state is not None:
                        self._rng.setstate(state)
                    self._trace = tuple(trace)
                    raise
                trace.extend(
                    (self._round, i, i + 1, u, decision)
                    for i, u, decision in zip(pairs, uniforms, decisions, strict=True)
                )
                self._round += 1
            self._trace = tuple(trace)
            return [entry[-1] for entry in trace]

    REST2 = Rest2
    __all__.extend(["Rest2", "REST2"])

    class Pimd(require_cpp().Pimd):
        """Propagate equal-mass free or trapped ring polymers in run units.

        Pass device="cuda" for GPU propagation. Local PILE requires device="cpu".
        CUDA accepts positive signed 64-bit steps_per_block values.
        Continue on the same unchanged Frame. Seeds are backend-specific.
        """

        def __new__(cls, *args, device="cpu", **kwargs):
            if device == "cpu":
                return super().__new__(cls)
            return backend_type(device, "Pimd", "_CudaPimd")(*args, **kwargs)

        def __init__(self, *args, device="cpu", **kwargs):
            super().__init__(*args, **kwargs)

    __all__.extend(["HRemd", "Pimd"])
