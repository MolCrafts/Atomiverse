"""All-atom charge equilibration."""

from atomiverse._binding import backend_type


def QEq(cutoff: float, qtot: float = 0.0, *, device: str = "cpu"):
    """Equilibrate charges within an inclusive cutoff at fixed total charge.

    Select a CPU or single CUDA device with device="cpu" or device="cuda".
    Register each type with set_type(type, chi, eta) in run units. Calling
    run(frame, units=...) replaces only atoms.charge, in the Frame's units.
    For neutral shielded charges supply positive gamma [inverse length] as
    the fourth argument for every type. Use the full hardness diagonal eta.
    MD.set_observer updates charges before each force evaluation.
    """
    return backend_type(device, "QEq", "_CudaQEq")(cutoff, qtot)
