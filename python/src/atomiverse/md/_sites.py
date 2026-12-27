"""Local MD site tables and fixed wall observers."""

from atomiverse._binding import backend_type


def VirtualSites(*, device: str = "cpu"):
    """Define massless sites by tag. MD.set_observer copies one table per driver."""
    return backend_type(device, "VirtualSites", "_CudaVirtualSites")()


def FixWallLJ93(axis, side, wall_pos, epsilon, sigma, cutoff, *, device: str = "cpu"):
    """Fixed LJ 9-3 plane in run units. Use side -1 (low) or +1 (high).

    Register with MD.set_observer and read last_reaction after run.
    """
    return backend_type(device, "FixWallLJ93", "_CudaFixWallLJ93")(
        axis, side, wall_pos, epsilon, sigma, cutoff
    )


def FixWallLJ126(axis, side, wall_pos, epsilon, sigma, cutoff, *, device: str = "cpu"):
    """Fixed LJ 12-6 plane in run units. Use side -1 (low) or +1 (high).

    Register with MD.set_observer and read last_reaction after run.
    """
    return backend_type(device, "FixWallLJ126", "_CudaFixWallLJ126")(
        axis, side, wall_pos, epsilon, sigma, cutoff
    )
