"""Periodic Voronoi site volumes."""

from atomiverse._binding import backend_type


class VoronoiVolume:
    """Compute unweighted periodic site volumes on 'cpu' (default) or 'cuda'.

    An unknown device or a missing native binding raises ValueError.
    """

    def __init__(self, *, device: str = "cpu") -> None:
        self._cpp = backend_type(device, "VoronoiVolume", "_CudaVoronoiVolume")()

    def volumes(self, frame) -> list[float]:
        """Return volumes in Å³ in input row order without modifying the frame.

        Supply a nonempty molpy.Frame in physical units with finite x, y and z
        coordinates and a fully periodic orthorhombic box at the origin.
        Missing coordinates, an open axis, a nonzero box origin or a periodic
        separation below 1e-6 Å raise RuntimeError. Empty frames, nonfinite
        coordinates and missing or tilted boxes raise ValueError.
        """
        return self._cpp.volumes(frame)
