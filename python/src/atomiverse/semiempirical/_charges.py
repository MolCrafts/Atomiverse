"""Partial charge models for molecular graphs."""

from atomiverse._binding import _cpp, backend_type

from ._nddo import AM1
from .gasteiger import GasteigerCharges


#: AM1-BCC / ABCG2 partial charges — the GAFF / GAFF2 charge model, at the frame's
#: geometry. The molecule is a molpy.Atomistic chemical graph::
#:
#:     model = atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=-1), correction="bcc")
#:     charges = model.assign(molecule)  # owned float64 charges [e], graph unchanged
def AM1BCCCharges(method=None, correction: str = "bcc", *, device: str | None = None):
    """Select the SCF device for fixed-geometry AM1-BCC or ABCG2.

    For ions pass AM1(charge=...) and select device="cuda" here. The
    standalone charge model takes the method's parameters and runs its own
    closed-shell solve. CUDA uses a density tolerance of at most 1e-13.
    Graph corrections always run on the host.
    """
    if method is None:
        method = AM1()
    if device is None:
        device = getattr(method, "device", "cpu")
    if device != "cpu" and getattr(method, "sto6g", False):
        raise ValueError("AM1 with STO-6G overlaps requires a local CPU calculation")
    if isinstance(method, getattr(_cpp, "_CudaAM1", ())):
        controls = method
        method = AM1(controls.charge, controls.multiplicity)
        method.set_convergence(controls.density_tol, controls.energy_tol)
        method.set_max_iter(controls.max_iter)
    return backend_type(device, "AM1BCCCharges", "_CudaAM1BCCCharges")(method, correction)


AM1BCCCharges.__module__ = __package__

__all__ = ["AM1BCCCharges", "GasteigerCharges"]
