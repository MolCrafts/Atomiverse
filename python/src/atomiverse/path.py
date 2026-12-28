"""Reaction paths, Cartesian strings, elastic bands and replica methods."""

from ._binding import backend_type, has_domain, require_cpp, require_domain

require_domain(__name__, "path")

EigenvectorFollowing = require_cpp().EigenvectorFollowing
Irc = require_cpp().Irc
MECP = require_cpp().MECP
NEB = require_cpp().NEB
SaddleConverged = require_cpp().SaddleConverged
StringMethod = require_cpp().StringMethod
__all__ = ["EigenvectorFollowing", "Irc", "MECP", "NEB", "SaddleConverged", "StringMethod"]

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
            """Advance n_blocks deterministic blocks on the same centroid Frame."""
            super().run(frame, n_blocks * self._block)

    class Pimd(require_cpp().Pimd):
        """Propagate equal-mass free or trapped ring polymers in run units.

        Physical-mass microcanonical RPMD production (mode="rpmd") currently
        requires device="cpu".
        Initialize with distinct bead Frames or start with identical copies of
        the centroid. Periodic LJ accepts ix, iy, iz on all beads or infers
        unambiguous shortest links when all image columns are absent. Each block advances steps_per_block steps.
        For ordinary PIMD (mode="pimd"), pass device="cuda" for GPU propagation.
        Local PILE requires device="cpu".
        CUDA accepts positive signed 64-bit steps_per_block values.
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
