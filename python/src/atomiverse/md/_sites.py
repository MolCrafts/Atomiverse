"""Local MD site tables and wall faces."""

from atomiverse._binding import backend_type


def VirtualSites(*, device: str = "cpu"):
    """Define massless sites by tag. MD.set_observer copies one table per driver."""
    return backend_type(device, "VirtualSites", "_CudaVirtualSites")()


def FixWallLJ93(axis, side, wall_pos, epsilon, sigma, cutoff, *, ramp=None, device: str = "cpu"):
    """LJ 9-3 plane in run units. Use side -1 (low) or +1 (high).

    Register once with MD.set_observer, including for fixed CUDA faces.
    CPU drivers also accept MD.set_evaluator. Read last_reaction after run.

    On CPU, ramp=(stop, first, last) moves the face linearly from wall_pos
    to stop over inclusive Verlet steps [first, last], holding each endpoint
    outside the interval. The read-only ramp property returns this tuple
    or None for a fixed face. Evaluate always samples wall_pos.
    """
    if ramp is not None and device == "cuda":
        raise ValueError("FixWallLJ93 ramp requires device='cpu'")
    face = backend_type(device, "FixWallLJ93", "_CudaFixWallLJ93")
    if ramp is None:
        return face(axis, side, wall_pos, epsilon, sigma, cutoff)
    stop, first, last = ramp
    return face(axis, side, wall_pos, epsilon, sigma, cutoff, stop, first, last)


def FixWallLJ126(axis, side, wall_pos, epsilon, sigma, cutoff, *, device: str = "cpu"):
    """Fixed LJ 12-6 plane in run units. Use side -1 (low) or +1 (high).

    Register with MD.set_observer and read last_reaction after run.
    """
    return backend_type(device, "FixWallLJ126", "_CudaFixWallLJ126")(axis, side, wall_pos, epsilon, sigma, cutoff)
