"""Unit styles for the Python entry points.

A run's unit style belongs to its driver (``Driver::set_units``): every
parameter, the timestep, temperatures, pressures and the frame are in that
style. A Frame carrying ``meta["units_style"]`` is adapted at the run
boundary and written back in its original units. Call
:func:`set_units` near the top of a script; every
``MD`` / ``Minimize`` / ``Evaluate`` constructed afterwards without an
explicit ``units=`` runs in that style. A driver keeps the style it was
constructed with, so changing the default later never alters a driver that
already exists.
"""

from __future__ import annotations

#: The unit styles.
STYLES: tuple[str, ...] = (
    "lj",
    "real",
    "metal",
    "si",
    "cgs",
    "electron",
    "micro",
    "nano",
)

_default = "lj"


def _check(style: str) -> str:
    if style not in STYLES:
        raise ValueError(f"units: unknown style {style!r} ({', '.join(STYLES)})")
    return style


def set_units(style: str) -> None:
    """Set the unit style of drivers constructed from now on.

    ``MD``, ``Minimize`` and ``Evaluate`` created afterwards without
    ``units=`` run in ``style`` (default ``"lj"``). Existing
    drivers keep theirs.
    """
    global _default  # noqa: PLW0603 - the default style belongs to the module
    _default = _check(style)


def units_style() -> str:
    """The style new drivers adopt when no ``units=`` is given."""
    return _default


def resolve(units: str | None) -> str:
    """``units`` when given, else the current default."""
    return _default if units is None else _check(units)
