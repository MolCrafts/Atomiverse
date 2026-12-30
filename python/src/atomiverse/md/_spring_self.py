"""Per-atom harmonic restraints for molecular dynamics."""

from atomiverse._binding import backend_type


def FixSpringSelf(K, direction="xyz", type_id=None, *, ramp=None, device: str = "cpu"):
    """Tether atoms to their initial unwrapped positions with stiffness K.

    K is energy per squared length in run units. Choose xyz, xy, xz, yz,
    x, y or z and optionally select an initial type_id.
    A constant K must be positive. On CPU, ramp=(K_stop, first, last)
    varies K linearly between finite nonnegative endpoints over absolute
    steps 0 <= first < last. The endpoints hold outside the interval.
    The read-only ramp property returns this tuple or None for constant K.
    A zero-step run refreshes the current stiffness without advancing it.
    Use a full Frame on one rank with Verlet. Pass the spring to
    MD.set_evaluator on the same device. Continued runs on the same Frame
    keep origins by tag. Read last_energy in run units after MD.run.
    """
    if ramp is not None and device == "cuda":
        raise ValueError("FixSpringSelf stiffness ramps require device='cpu'")
    native = backend_type(device, "FixSpringSelf", "_CudaFixSpringSelf")
    if ramp is None:
        return native(K, direction, type_id)
    stop, first, last = ramp
    return native(K, stop, first, last, direction, type_id)
