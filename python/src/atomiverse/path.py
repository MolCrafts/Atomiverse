"""Reaction paths, Cartesian strings, elastic bands and replica methods."""

import math
import random

from ._binding import backend_type, has_domain, require_cpp, require_domain

require_domain(__name__, "path")

Dimer = require_cpp().Dimer
EigenvectorFollowing = require_cpp().EigenvectorFollowing
Irc = require_cpp().Irc
MECP = require_cpp().MECP
NEB = require_cpp().NEB
SaddleConverged = require_cpp().SaddleConverged
GrowingString = require_cpp().GrowingString
StringMethod = require_cpp().StringMethod
__all__ = ["MECP", "NEB", "Dimer", "EigenvectorFollowing", "GrowingString", "Irc", "SaddleConverged", "StringMethod"]

if has_domain("md"):
    HRemd = require_cpp().HRemd
    Rpmd = require_cpp().Rpmd
    __all__.append("Rpmd")

    class _Production(Rpmd):
        def __init__(
            self,
            n_beads=4,
            temperature=300.0,
            dt=0.5,
            steps_per_block=10,
            *,
            k_external=0.0,
            units=None,
        ):
            from operator import index

            self._block = index(steps_per_block)
            if self._block <= 0:
                raise ValueError("steps_per_block must be positive")
            super().__init__(n_beads, temperature, dt, k_external, units)

        def run(self, frame, n_blocks):
            """Advance n_blocks blocks on the same centroid Frame."""
            super().run(frame, n_blocks * self._block)

    class Rest2(require_cpp().Rest2):
        """Fixed-temperature REST2 exchange in metal units.

        Supply uniform epsilon, sigma, spring and length, or pass coeffs
        (one LJTypeCoeff per unordered atoms.type_id pair, including diagonals)
        and bond_coeffs (bonds.type_id to (spring, length)). Both forms use a
        common cutoff and exclude direct bonds from nonbonded interactions.
        The read-only coeffs and bond_coeffs properties return copies with
        the original type IDs. Uniform parameters use LJ pair (0, 0) and bond type 1.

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
                    raise ValueError("Supply at least two slots and one lambda per slot")
                if not all(math.isfinite(value) and value > 0 for value in self._lambdas):
                    raise ValueError("Rest2 requires positive finite lambdas")
                if len(set(self._lambdas)) != len(self._lambdas):
                    raise ValueError("Rest2 requires distinct lambdas")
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
                raise ValueError("Rest2.run requires replicas and lambdas")
            if n_exchanges < 0:
                raise ValueError("n_exchanges must be nonnegative")
            slots = (frame, *self._replicas)
            if len(set(map(id, slots))) != len(slots):
                raise ValueError("Rest2 requires distinct frames")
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
                    decisions = self._attempt_round(slots[start:stop], self._lambdas[start:stop], uniforms)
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

    __all__.append("Rest2")

    class Pimd(require_cpp().Pimd):
        """Propagate equal-mass free or trapped ring polymers in run units.

        Physical-mass RPMD (mode="rpmd") requires device="cpu". It runs
        microcanonically by default. With an evaluator, enable canonical
        sampling via set_local_pile(tau_centroid, seed=1) before run.
        Initialize with distinct bead Frames or start with identical copies of
        the centroid. For RPMD, omit the box for a nonperiodic ring or use
        the same fixed, fully periodic box on every bead.
        Supply ix, iy, iz on all beads for explicit positions r + H @ image,
        including zero images. If omitted everywhere, the shortest Cartesian
        links must be unique and close without winding. Positions are averaged
        before wrapping. Each block advances steps_per_block steps.
        For ordinary PIMD (mode="pimd"), pass device="cuda" for GPU propagation.
        Local PILE requires device="cpu".
        Continue on the same unchanged Frame. Seeds are backend-specific.
        """

        def __new__(cls, *args, device="cpu", mode="pimd", **kwargs):
            if mode == "rpmd":
                if device != "cpu":
                    raise ValueError("RPMD production requires device='cpu'")
                return _Production(*args, **kwargs)
            if mode != "pimd":
                raise ValueError("mode must be 'pimd' or 'rpmd'")
            if device == "cpu":
                return super().__new__(cls)
            return backend_type(device, "Pimd", "_CudaPimd")(*args, **kwargs)

        def __init__(self, *args, device="cpu", mode="pimd", **kwargs):
            super().__init__(*args, **kwargs)

    __all__.extend(["HRemd", "Pimd"])

if hasattr(require_cpp(), "CudaStringMethod"):
    CudaStringMethod = require_cpp().CudaStringMethod
    __all__.append("CudaStringMethod")
