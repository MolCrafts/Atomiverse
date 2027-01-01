"""Periodic Voronoi site volumes."""

from atomiverse._binding import backend_type


def VoronoiVolume(*, device: str = "cpu"):
    """Compute unweighted periodic site volumes on 'cpu' or 'cuda'.

    Call volumes(frame) on a nonempty molpy.Frame in physical units with
    finite x, y and z coordinates and a fully periodic orthorhombic box
    at the origin. The returned list gives Å³ in input row order. The frame
    is unchanged. Missing coordinates, an open axis, a nonzero box origin
    or a periodic separation below 1e-6 Å raise RuntimeError. Empty frames,
    nonfinite coordinates and missing or tilted boxes raise ValueError.
    """
    return backend_type(device, "VoronoiVolume", "_CudaVoronoiVolume")()
