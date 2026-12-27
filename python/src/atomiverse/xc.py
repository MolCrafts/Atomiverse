"""Spin-resolved point and grid exchange-correlation operators in atomic units."""

from atomiverse._binding import _cpp, require_domain

if not hasattr(_cpp, "evaluate_xc"):
    require_domain(__name__, "pw")

PbeEndpoint = _cpp.PbeEndpoint
evaluate_xc = _cpp.evaluate_xc

if hasattr(_cpp, "xc_pbe_spin_grid"):
    SpinDensityPolicy = _cpp.SpinDensityPolicy
    xc_pbe_spin_grid = _cpp.xc_pbe_spin_grid
