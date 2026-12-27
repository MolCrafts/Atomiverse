"""Cartesian strings and elastic bands, plus replica exchange and path integrals with md."""

from ._binding import has_domain, require_cpp, require_domain

require_domain(__name__, "path")

EigenvectorFollowing = require_cpp().EigenvectorFollowing
NEB = require_cpp().NEB
SaddleConverged = require_cpp().SaddleConverged
StringMethod = require_cpp().StringMethod
__all__ = ["EigenvectorFollowing", "NEB", "SaddleConverged", "StringMethod"]

if has_domain("md"):
    HRemd = require_cpp().HRemd
    Pimd = require_cpp().Pimd
    __all__.extend(["HRemd", "Pimd"])
