"""Displacement field for local molecular dynamics."""

from atomiverse._binding import backend_type


def FixDfield(
    Dx: float,
    Dy: float,
    Dz: float,
    polarization_feedback: bool = False,
    *,
    device: str = "cpu",
):
    """Apply a displacement field in run units (V/Å for real and metal).

    Pass to MD.set_evaluator on the same device. Supply charges and an
    orthorhombic cell. Feedback screens only z and requires positive volume.
    Call set_field or set_polarization_feedback between runs. Read last_energy,
    last_Pz (charge per area) and last_Ez (field units) after MD.run.
    """
    field = backend_type(device, "FixDfield", "_CudaFixDfield")(Dx, Dy, Dz)
    field.set_polarization_feedback(polarization_feedback)
    return field
