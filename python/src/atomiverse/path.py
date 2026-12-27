"""Cartesian strings and elastic bands, plus replica exchange and path integrals with md."""

from ._binding import has_domain, require_cpp, require_domain

require_domain(__name__, "path")

NEB = require_cpp().NEB
StringMethod = require_cpp().StringMethod
__all__ = ["NEB", "StringMethod"]

if has_domain("md"):
    HRemd = require_cpp().HRemd
    Pimd = require_cpp().Pimd
    __all__.extend(["HRemd", "Pimd"])

if hasattr(require_cpp(), "CudaStringMethod"):
    CudaStringMethod = require_cpp().CudaStringMethod
    __all__.append("CudaStringMethod")
