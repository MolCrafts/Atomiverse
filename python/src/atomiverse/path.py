"""Cartesian strings, elastic bands and, with the md module, path integral dynamics."""

from ._binding import has_domain, require_cpp, require_domain

require_domain(__name__, "path")

NEB = require_cpp().NEB
StringMethod = require_cpp().StringMethod
__all__ = ["NEB", "StringMethod"]

if has_domain("md"):
    Pimd = require_cpp().Pimd
    __all__.append("Pimd")
