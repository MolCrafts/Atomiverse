"""Dipole derivatives and infrared intensities under rigid motion."""

from dataclasses import dataclass

import atomiverse as atv
from catalog import cases
from model import Case
from systems import water

from symmetry import _rotation


@dataclass(frozen=True)
class Infrared(Case):
    name: str
    basis: str
    needs: tuple[str, ...] = ("ATV_BUILD_HF", "ATV_BUILD_VIB")


@cases("row", [Infrared("rhf-ir", "STO-3G")])
def test_neutral_dipole_response_is_translation_free_and_ir_bands_survive_rotation(row, check):
    system = water()
    spectra = []
    for label, geometry in (("initial", system), ("rotated", system.rotated(_rotation()))):
        frame = geometry.frame()
        rhf = atv.scf.RHF(row.basis, tol=1e-12)
        rhf.set_convergence(1e-12, residual=1e-10)
        h, d = atv.scf.RHFHessian(rhf).run(frame, return_dipole_derivatives=True)
        check(f"{label}_neutral", abs(d.reshape(-1, 3, 3).sum(axis=0)), 1e-8, "e")
        modes = atv.vibration.Hessian().run_from_cartesian(frame, h)
        spectra.append(atv.vibration.ir_intensities(frame, modes.normal_modes, d))
    check("rotated_bands", abs(spectra[0] - spectra[1]), 1e-6, "km/mol")
