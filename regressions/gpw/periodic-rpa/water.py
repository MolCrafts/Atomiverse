import molpy
import numpy as np
from atomiverse.gpw import GpwDft, Kind

xyz = np.array([[6, 5, 5], [7.81, 5, 5], [5.55, 6.75, 5]])
bohr = 0.52917721092
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.ortho((np.array([12, 11, 10]) * bohr).tolist())
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
for axis, values in zip("xyz", xyz.T):
    atoms.insert(axis, values * bohr)
frame["atoms"] = atoms
method = GpwDft(
    [
        Kind(1, "DZVP-MOLOPT-GTH", "GTH-PBE-q1"),
        Kind(8, "DZVP-MOLOPT-GTH", "GTH-PBE-q6"),
    ],
    600,
    "PBE",
    tol=1e-11,
    residual_tol=1e-11,
    eps_default=1e-10,
)
method.build(frame)
if not method.run(frame).converged:
    raise RuntimeError("PBE did not converge")
rpa = method.direct_rpa()
print(rpa.e_scf, rpa.e_corr, rpa.n_occ, rpa.n_virt)
if (rpa.n_occ, rpa.n_virt) != (4, 19):
    raise ValueError("Expected all four occupied and 19 virtual orbitals")
if not abs(rpa.e_corr - (-0.29833154506935)) <= 1e-6:
    raise ValueError("Water correlation differs from CP2K 2026.2 by more than 1e-6 Ha")
