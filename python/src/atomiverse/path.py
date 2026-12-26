"""Cartesian elastic bands between tagged molpy Frames."""

from ._binding import _cpp, require_domain

require_domain(__name__, "path")

NEB = _cpp.NEB
__all__ = ["NEB"]
