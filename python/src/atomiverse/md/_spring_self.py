"""Per-atom harmonic restraints for molecular dynamics."""

from atomiverse._binding import backend_type


def FixSpringSelf(K, direction="xyz", type_id=None, *, device: str = "cpu"):
    """Tether atoms to their initial unwrapped positions with stiffness K.

    K is energy per squared length in run units. Choose xyz, xy, xz, yz,
    x, y or z and optionally select an initial type_id.
    Use device="cuda" for single-GPU Verlet with a full Frame. Pass it to
    MD.set_evaluator on the same device. Continued runs on the same Frame
    keep origins by tag. Read last_energy in run units after MD.run.
    """
    return backend_type(device, "FixSpringSelf", "_CudaFixSpringSelf")(
        K, direction, type_id
    )
