"""Single-device generalized Born solvents for Evaluate(device="cuda").

Index intrinsic radii (run lengths) and dimensionless screens by type_id.
Use run lengths for the cutoff, relative permittivities for solute and
solvent, and kJ/mol/nm² for gamma. Set gamma to zero to disable ACE.
"""

from atomiverse._binding import backend_type

GbObc1 = backend_type("cuda", "GbObc1", "_CudaGbObc1")
GbObc2 = backend_type("cuda", "GbObc2", "_CudaGbObc2")

__all__ = ["GbObc1", "GbObc2"]
