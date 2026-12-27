"""Periodic Voronoi site volumes."""

from atomiverse._binding import backend_type


def VoronoiVolume(*, device: str = "cpu"):
    """Compute unweighted periodic site volumes on 'cpu' or 'cuda'.

    Call volumes(frame) on a fully periodic orthorhombic snapshot in physical
    units. A minimum-image separation below 1e-6 Å raises RuntimeError,
    including across a box face. Returns Å³ in input row order without changing the frame.
    """
    return backend_type(device, "VoronoiVolume", "_CudaVoronoiVolume")()
