"""Cartesian elastic bands and, with the md module, replica exchange and path integral dynamics."""

from ._binding import has_domain, require_cpp, require_domain

require_domain(__name__, "path")

NEB = require_cpp().NEB
__all__ = ["NEB"]

if has_domain("md"):
    HRemd = require_cpp().HRemd
    Pimd = require_cpp().Pimd
    __all__.extend(["HRemd", "Pimd"])
