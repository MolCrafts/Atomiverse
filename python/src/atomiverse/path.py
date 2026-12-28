"""Reaction paths, Cartesian strings, elastic bands and replica methods."""

from ._binding import backend_type, has_domain, require_cpp, require_domain

require_domain(__name__, "path")

EigenvectorFollowing = require_cpp().EigenvectorFollowing
Irc = require_cpp().Irc
NEB = require_cpp().NEB
SaddleConverged = require_cpp().SaddleConverged
StringMethod = require_cpp().StringMethod
__all__ = ["EigenvectorFollowing", "Irc", "NEB", "SaddleConverged", "StringMethod"]

if has_domain("md"):
    HRemd = require_cpp().HRemd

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

if hasattr(require_cpp(), "CudaStringMethod"):
    CudaStringMethod = require_cpp().CudaStringMethod
    __all__.append("CudaStringMethod")
