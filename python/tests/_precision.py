"""Bounds of a check on a CUDA build that works in FP32.

``_cpp._cuda_precision`` names the arithmetic of the installed extension. A
``mixed`` build keeps the coordinates a force kernel reads, the charges and the
pair terms in FP32; a ``single`` build also the velocities, the masses and the
low part of the positions. The CPU and a ``double`` build keep every bound at
its FP64 value. The C++ twin is ``tests/cuda/precision_helpers.h``.
"""

from __future__ import annotations

import numpy as np
from atomiverse._binding import _cpp

#: Relative spacing of FP32: one rounding errs by at most half of it.
EPS32: float = float(np.finfo(np.float32).eps)


def narrowed(device: str, column: str = "force") -> bool:
    """True when ``device`` keeps ``column`` in FP32.

    ``"force"`` is what a force kernel reads and sums, ``"integration"`` what
    an integrator or a thermostat updates.
    """
    kept = {"force": ("mixed", "single"), "integration": ("single",)}[column]
    return device == "cuda" and _cpp._cuda_precision in kept


def tolerance(device: str, fp64: float, scale: float, column: str = "force") -> float:
    """Bound of a check whose operands ``device`` keeps as ``column``.

    Returns ``fp64`` in FP64, else at least ``scale`` roundings: the size of the
    summed terms times the amplification of an error, derived at each use.
    """
    return max(fp64, scale * EPS32) if narrowed(device, column) else fp64


def motion_tolerance(
    device: str, steps: int, dt: float, *, stiffness: float, force: float, mass: float, extent: float, speed: float
) -> tuple[float, float]:
    """Bounds ``(position, velocity)`` of the state after ``steps`` steps; zero in FP64.

    A coordinate rounded in a cell of edge ``extent`` moves a force by
    ``stiffness * EPS32 * extent``, and its terms round by ``EPS32 * force``.
    In ``single`` two kicks per step round the velocity and one drift per step
    the position; in the well of ``stiffness``, of angular frequency w, a
    position error d becomes a velocity error w * d within a radian. The atoms
    move, so every step rounds anew and the errors of the steps add in
    quadrature.

    Args:
        stiffness: Sum of the second derivatives of an atom's terms.
        force: Sum of the magnitudes of an atom's force terms.
        mass: Smallest mass in units of force * time^2 / length.
        speed: Largest speed.
    """
    velocity = tolerance(device, 0.0, (stiffness * extent + force) / mass * dt * np.sqrt(steps))
    velocity += tolerance(device, 0.0, np.sqrt(2 * steps) * speed, "integration")
    position = velocity * steps * dt
    rounded = tolerance(device, 0.0, np.sqrt(steps + 1) * extent, "integration")
    frequency = np.sqrt(stiffness / mass)
    return position + rounded, velocity + frequency * min(frequency * steps * dt, 1.0) * rounded
