"""CPU plane-wave DFT with immutable norm-conserving potentials.

Compute forces and stress for a periodic silicon pair at Gamma::

    import molpy
    import numpy as np
    from atomiverse.pw import PW, GthPseudopotential

    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(6.0)
    atoms = molpy.Block()
    for axis, end in zip("xyz", [3.8, 3.2, 3.0]):
        atoms.insert(axis, np.array([2.0, end]))
    atoms.insert("atomic_number", np.array([14, 14], dtype=np.uint32))
    atoms.insert("mass", np.full(2, 28.0855))
    frame["atoms"] = atoms

    potential = GthPseudopotential(14, "GTH-PBE-q4")
    pw = PW(potentials=[potential], ecut_ry=12.0, k_mesh=1, xc="PBEsol", qe_pw92=True)
    pw.fft_grid = (40, 40, 40)
    pw.smearing = "fermi_dirac"
    pw.degauss = 0.02  # Ry
    pw.extra_bands = 2
    pw.mix_beta = 0.2
    pw.max_iter = 200
    pw.tol = 1e-9
    forces = pw.forces(frame)
    if not pw.last_result.converged:
        raise RuntimeError("PW did not converge")
    stress = pw.stress(frame)
    print(pw.last_result.energy_ha, forces, stress)

Set ``qe_pw92=True`` at construction to reproduce Quantum ESPRESSO 7.6
rounding of PW92 correlation in the PBE family and ``xc="PW86PBE"``.
The default uses native LibXC-compatible coefficients except for
spin-polarized first-order Methfessel–Paxton (MP1) calculations with
PBE, PBEsol, RevPBE or RPBE. Those use QE rounding regardless of
``qe_pw92``. Other functionals reject this option.

With unchanged geometry and settings these calls share one SCF. Use
``pw.run(frame)`` for energy alone. The energy includes the entropy term
``e_entropy`` (−TS in Ry). Stress is compression-positive in xx, yy, zz,
xy, xz, yz order. Multiply by the volume in Å³ to obtain the extensive
virial in ``frame.meta["stress"]`` (eV). For spin-polarized Fermi–Dirac
calculations set ``spin_polarized = True`` and use ``multiplicity`` to seed
the spin split. The two channels share one chemical potential.

``UpfPseudopotential(path)`` reads a scalar NC UPF once and checks its element,
valence and physical channels. Both providers use the same CPU PW operators.
Supply one provider for each atomic number in the frame. Provider order is
independent of atom order.
USPP, PAW and spin-orbit potentials are refused. Gamma phonons also exclude
NLCC. Use DfptPhonon().compute(pw, frame) with fixed occupations for signed
frequencies in cm⁻¹ and Cartesian force constants in eV/Å².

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
DfptPhonon = _cpp.DfptPhonon
DfptPhononResult = _cpp.DfptPhononResult
PW = _cpp.PW
PWResult = _cpp.PWResult
BerryPolarization = _cpp.BerryPolarization
BerryPolarizationResult = _cpp.BerryPolarizationResult
NormConservingPotential = _cpp.NormConservingPotential
GthPseudopotential = _cpp.GthPseudopotential
UpfPseudopotential = _cpp.UpfPseudopotential
__all__ = [
    "PW", "PWResult", "DfptPhonon", "DfptPhononResult",
    "BerryPolarization", "BerryPolarizationResult",
    "NormConservingPotential", "GthPseudopotential", "UpfPseudopotential",
]
