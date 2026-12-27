"""Uniform cosine field for local molecular dynamics."""

from atomiverse._binding import backend_type


def FixOscillatingEfield(
    Ex0: float,
    Ey0: float,
    Ez0: float,
    period: float,
    dt: float,
    phase: float = 0.0,
    *,
    device: str = "cpu",
):
    """Apply a cosine field to charges in an orthorhombic cell.

    Choose the same device as MD ("cpu" or "cuda"). Edit amplitudes in run
    field units, period in run time units or phase in radians before run().
    The next kick uses the new field at the completed step. The integrator
    overrides the constructor or set_timestep value in the read-only dt.
    """
    return backend_type(device, "FixOscillatingEfield", "_CudaFixOscillatingEfield")(
        Ex0, Ey0, Ez0, period, dt, phase
    )
