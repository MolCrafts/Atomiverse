"""Periodic plane-wave DFT with immutable norm-conserving potentials.

Construct a physical provider once and share it between independent methods::

    from atomiverse.pw import D2, PW, GthPseudopotential
    potential = GthPseudopotential(14, "GTH-PBE-q4")
    pw = PW(potentials=[potential], ecut_ry=15.0, k_mesh=2, dispersion=D2())
    result = pw.run(frame)
    forces = pw.forces(frame)

CudaPW requires CUDA 12.4+, ``k_mesh=1`` and positive ``max_iter``. Set
``smearing="fermi_dirac"`` before solving. Fixed occupations require
``spin_polarized=True`` and exclude TS. CUDA TS is standalone only.

Use ``dispersion=TS()`` with PW or CudaPW for restricted Gamma PBE,
Fermi–Dirac smearing and UPF atomic densities (H through Ar). PWResult
includes the explicit correction in ``ts_energy_ha``, site volumes in Bohr³
in ``ts_volumes`` and dimensionless effective/free ratios in ``ts_ratios``.

Omit ``dispersion`` for no correction. ``D2(scale=0.75, cutoff_bohr=200)``
uses PBE's s6 and the inclusive image cutoff in Bohr. Optional ``elements``
maps atomic numbers to (C6 in Ry Bohr⁶, radius in Bohr) overrides.

``UpfPseudopotential(path)`` reads a scalar NC UPF once and checks its element,
valence and physical channels. Both providers use the same PW operators.
Supply one provider for each atomic number in the frame. Provider order is
independent of atom order.
Scalar XML UPFs support nonlinear core correction when core_correction is true
and PP_NLCC supplies the radial core density. Positional UPF v1 cores, USPP,
PAW and spin-orbit potentials are refused.
Gamma phonons also exclude NLCC. Use ``DfptPhonon().compute(pw, frame)``
with fixed occupations for signed frequencies in cm⁻¹ and Cartesian force
constants in eV/Å².

Frame positions and forces use Angstrom and eV/Angstrom; PWResult energies use
Ry (``energy``) and Ha (``energy_ha``). ``run`` preserves force columns;
``forces`` overwrites them. ``stress`` returns mechanical stress in eV/A^3.
SCF controls remain writable on the method. Mount the method with
``MD.set_evaluator(pw)`` to reuse the same electronic loop in dynamics.
The C++ public NC interface also supports independent third-party providers;
Python subclass callbacks are outside this implementation slice.
"""
from __future__ import annotations
from atomiverse._binding import _cpp, require_domain
require_domain(__name__, "pw")
D2 = _cpp.D2
TS = _cpp.TS
DfptPhonon = _cpp.DfptPhonon
DfptPhononResult = _cpp.DfptPhononResult
PW = _cpp.PW
PWResult = _cpp.PWResult
BerryPolarization = _cpp.BerryPolarization
BerryPolarizationResult = _cpp.BerryPolarizationResult
NormConservingPotential = _cpp.NormConservingPotential
GthPseudopotential = _cpp.GthPseudopotential
UpfPseudopotential = _cpp.UpfPseudopotential
Bands = _cpp.Bands
BandsResult = _cpp.BandsResult
Dos = _cpp.Dos
DosResult = _cpp.DosResult
__all__ = [
    "Bands", "BandsResult", "Dos", "DosResult",
    "D2", "TS", "PW", "PWResult", "DfptPhonon", "DfptPhononResult",
    "BerryPolarization", "BerryPolarizationResult",
    "NormConservingPotential", "GthPseudopotential", "UpfPseudopotential",
]
if hasattr(_cpp, "CudaPW"):
    CudaPW = _cpp.CudaPW
    __all__.append("CudaPW")
