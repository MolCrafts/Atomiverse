"""Harmonic vibrational analysis.

What this computes
------------------
Near a stationary point — a geometry where every force vanishes — the
potential energy surface is well approximated by a quadratic form, i.e. by a
set of coupled springs. That is the **harmonic approximation**, and the
matrix of second derivatives of the energy with respect to the nuclear
Cartesian coordinates — the **Hessian** — is what turns a single geometry
into a spectrum. Diagonalizing it splits the coupled springs into
independent oscillations, the **normal modes**, each with one characteristic
frequency; those frequencies are reported as **wavenumbers** (a frequency
divided by the speed of light, the unit spectroscopy quotes, [cm⁻¹]).

``Hessian.run(frame)`` builds the matrix by CENTRAL FINITE DIFFERENCES — it moves each
coordinate a little either way and takes the difference of the forces,
rather than differentiating the energy expression analytically. Concretely
it displaces every Cartesian coordinate by ``±h`` (``h`` is fixed at 1e-3 Å),
differences the forces the registered evaluator produces, symmetrizes,
mass-weights, projects out the translations and rotations and diagonalizes
the rest. That is ``6N`` displaced force evaluations for ``N`` atoms (plus
one more at the restored geometry on the final pass) — the cost is the force
source's, so an electronic-structure evaluator on a large molecule is
expensive by construction.

=========================================  ==============================
``Hessian(...)``                           the molecular vibration driver
``HessianResult``                          molecular modes
``PartialHessianResult``                   anchored modes
=========================================  ==============================

Mobile and molecular modes
--------------------------
``run_partial(frame)`` retains every coordinate left mobile by ``atoms.fixed``
and ``fixed_axes``. The anchors can resist rigid motion, so this calculation
keeps all D modes and omits gas-phase thermochemistry.

For a free molecule, ``run()`` and ``run_from_cartesian()`` project out rigid motion.
Six of the ``3N`` Cartesian directions (five if the molecule is linear) are
not vibrations at all: they are rigid translations and rotations of the
whole molecule, which cost no energy and so carry no restoring force. They
are projected out *before* the diagonalization, so
``result.frequencies`` has exactly ``3N-6`` entries — ``3N-5`` for a linear
molecule, and NOTHING at all (an empty array) for a lone atom, which has no
vibration to report. A diatomic reports ONE frequency. It is never "``3N``
values with five near-zero ones to filter"; there is nothing to filter.

An IMAGINARY mode — a direction in which the energy curves *down*, so the
geometry is a saddle point and not a minimum — comes back as a NEGATIVE
wavenumber (the universal ``imaginary_freq=False`` chemistry convention),
and ``n_imaginary`` counts them.

Using a supplied Hessian
------------------------
Supply a finite, symmetric float64 NumPy array of shape (3N, 3N) in eV/Å².
Order coordinates as x, y, z for each atom in Frame order. The driver uses
standard masses from ``atomic_number`` and returns mass-weighted modes in
columns. This call preserves the force plan. Energy and entropy fields are
zero placeholders. Heat capacities use the projected spectrum::

    import atomiverse as atv

    result = atv.vibration.Hessian().run_from_cartesian(frame, hessian_ev_ang2)
    cv, cp = result.cv_tot, result.cp_tot  # Hartree/K per molecule at 298.15 K

Finite differences require a force source
-----------------------------------------
The force slot has no default: a run
with nothing registered raises ``RuntimeError``, because the Hessian of no
potential is not a physical zero. Pair styles and GFN0 need a
``NeighborList``. For GFN0 use a cutoff of 22 Å and a skin of 0.3 Å.
For a Lennard-Jones pair style, match its cutoff as follows::

    import atomiverse as atv

    driver = atv.vibration.Hessian()
    driver.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
    driver.set_neighbor(atv.neighbor.NeighborList(8.5, 1.0))
    result = driver.run(frame)
    print(result.frequencies)          # [cm^-1]
    print(result.zpe, result.g_thermal)  # [Hartree]

Finish configuring the driver before calling ``run()`` or ``run_partial()``.
The first call that builds the force plan locks all setters, even if a
later mask check fails. Setters then raise ``RuntimeError``. Use a new
``Hessian`` to change the configuration. Calling ``run_from_cartesian()``
alone leaves the driver configurable.

The harmonic approximation only means anything at a stationary point, so
MINIMIZE FIRST (:mod:`atomiverse.minimizer`). Running on a non-stationary
geometry does not fail; it silently returns the curvature of a slope,
usually with spurious imaginary modes.

Harmonic infrared intensities
------------------------------
``ir_intensities(frame, normal_modes, dipole_derivatives)`` returns integrated
electric-dipole strengths in km/mol in input column order. Pass the
dimensionless mass-weighted columns of ``result.normal_modes`` directly.
The (3N, 3) tensor in e has nuclear xyz rows in Frame order and three
dipole columns. Both inputs must be finite, C-contiguous float64 arrays
in the same axes. The caller supplies orthonormal modes using standard
atomic weights as described below. With a compatible closed-shell reference::

    h, d = atv.scf.RHFHessian(rhf).run(frame, return_dipole_derivatives=True)
    result = atv.vibration.Hessian().run_from_cartesian(frame, h)
    strengths = atv.vibration.ir_intensities(frame, result.normal_modes, d)

Every column is retained, including those with negative wavenumbers.
Interpret positive modes at a minimum as harmonic absorption bands.

Thermochemistry: RRHO, and the σ you must supply
-------------------------------------------------
The same frequencies give the molecule's finite-temperature thermodynamics
under the **RRHO** (rigid-rotor / harmonic-oscillator) model: the molecule
translates and rotates as a rigid body while its normal modes oscillate as
independent quantum harmonic oscillators. Out of that come ``zpe`` — the
**zero-point energy**, the vibrational energy the molecule still has at 0 K
because a quantum oscillator cannot be brought to rest — and the
temperature-dependent internal energy, enthalpy, entropy and Gibbs free
energy (``u_tot``, ``h_tot``, ``s_*``, ``g_tot``, ``g_thermal``).

After either molecular call, ``result.cv_tot`` and ``result.cp_tot`` give the
constant-volume and constant-pressure heat capacities in Hartree/K per
molecule at the configured temperature. At 0 K both raise ``ValueError``.
Use ``result.heat_capacities(temperature)`` for any finite positive temperature
in kelvin without changing either property. Rotations are
classical even at low temperature. Only strictly positive modes contribute,
with no quasi-RRHO correction. Fixed electronic degeneracy, pressure and
symmetry number have no effect on the capacities.

Four constructor arguments configure the stored values, all defaulted::

    atv.vibration.Hessian(temperature=298.15,   # [K]
               pressure=1.01325,    # [bar], default metal style: 1 atm
               multiplicity=1,       # 2S+1; 1 = closed-shell singlet
               symmetry_number=1)    # rotational σ — SEE BELOW

``temperature`` scales every thermal term; ``pressure`` enters the
translational entropy and nothing else; ``multiplicity`` (the spin
multiplicity ``M = 2S+1``, the number of degenerate spin orientations of the
electronic ground state) contributes the electronic entropy ``R ln M`` and
nothing else.

``symmetry_number`` is NOT auto-detected — nothing inspects the molecule's
point group for you. σ is the number of indistinguishable orientations the
molecule has under rotation (2 for H₂O, 3 for NH₃, 12 for benzene); it
divides the rotational partition function, so leaving the default of 1 on a
symmetric molecule OVERESTIMATES the rotational entropy by ``R ln σ`` and
therefore under-estimates ``g_tot``. Supply it yourself.

One convention to know before comparing numbers with another code: the
electronic energy ``E0`` is carried as ZERO. ``u_tot``, ``h_tot`` and
``g_tot`` are therefore the THERMAL parts of U, H and G — add your own
electronic energy (in Hartree) for an absolute one — and ``g_tot`` and
``g_thermal`` come back holding the same number.

Masses from atomic numbers
--------------------------
The analysis uses isotope-averaged IUPAC 2013 weights from
``atomic_number`` (Z = 1–42, 44–60, 62–83 or 90–92). For an interval it
uses the conventional value. Editing ``mass`` cannot select an isotope.
Tc, Pm, Po through Ac and elements beyond U lack a standard weight.
Unsupported numbers raise ``ValueError`` naming Z. Check the element
coverage of your force model separately.

No files unless you ask
-----------------------
``frequency_tsv`` and ``mode_xyz_prefix`` default to empty strings in Python.
Supply a TSV path to record every frequency. The trailer gives mode counts
for ``run_partial()`` and adds thermochemistry for ``run()``. Zero frequencies
are labeled real. Supply an XYZ prefix to write ``<prefix>_mode<k>.xyz`` for
each strictly positive frequency.

Units
-----
Frequencies [cm⁻¹]; Hessian [eV/Å²]; energies (ZPE, U, H, G) [Hartree];
entropies [Hartree/K]; temperature [run temperature]; pressure [run pressure]; positions [Å];
forces [eV/Å]; masses [amu]. The thermochemistry is in atomic units; 1 Hartree = 27.211386 eV.
(The Hessian stays in the engine's own eV/Å² — the mass-weighting step
converts internally on its way to the frequencies.)

Scope
-----
For crystals, use ``Phonon(na=1, nb=1, nc=1, *, acoustic_sum_rule=False)``.
For finite displacements, call ``run(frame)`` with LJCut or
``atv.potentials.StillingerWeber("Si")`` and a NeighborList covering the
interaction cutoff before adding skin. The Si potential includes angles
unless constructed with ``threebody=False``. The driver displaces each
coordinate by ±0.001 Å.

To supply force constants, pass a finite symmetric float64 supercell
matrix in eV/Å² to ``run_from_cartesian(frame, hessian_ev_ang2)``.
Order both axes by ia, ib, ic, unit atom, then xyz. Both calls derive
masses from the same IUPAC 2013 table using the unit frame's atomic numbers and return a
``PhononResult`` with all 3N supercell modes, including translations.
With ``acoustic_sum_rule=True`` the driver projects translations out of
the Cartesian matrix before mass weighting. Pass unit reciprocal coordinates to
``PhononDispersion().set_qfrac`` and call ``compute(result, frame)`` on that
path for a ``PhononDispersionResult`` in cm⁻¹. With ``with_modes=True``,
``dynamical_matrices`` (Hartree/Bohr²/amu) and ``normal_modes`` are complex128
arrays of shape (Q, 3n, 3n) for n unit atoms. Otherwise both are None.
Dimensionless mass-weighted columns follow ascending signed frequencies
and use cell phase exp(+2πi q·R). Phases and degenerate bases are arbitrary.
This path omits the nonanalytic LO–TO correction.
For a weighted mesh, pass its wavenumbers and q points to
``phonon_thermodynamics`` with weights and temperatures in K to obtain
harmonic Helmholtz energies and heat capacities per unit cell.

With a full symmetric float64 Hessian in eV/Å², use
``path.compute_from_cartesian(unit, supercell, hessian, na, nb, nc, hessian_units="eV/Angstrom^2")``.
Supply periodic frames in image (ia, ib, ic) then basis order with xyz per atom.
Masses follow the same IUPAC 2013 table. The method checks translated blocks, shares
force constants among shortest images and keeps all signed branches in cm⁻¹.

For a 3D insulator with analytic zero-field force constants, call
``path.gamma_frequencies_cm(result, frame, directions=d, born_charges=z, dielectric=eps)``.
Supply nonzero Cartesian vectors (Q, 3), neutral Born charges (N, 3, 3)
in e indexed by unit atom, polarization and displacement, and symmetric
positive definite electronic relative permittivity (3, 3). The signed
Γ limits (Q, 3N) in cm⁻¹ leave the fractional path unchanged.

For plane-wave forces, pass a configured ``atv.pw.PW`` to
``Phonon.set_evaluator`` before the first run. The driver keeps it alive.
Use a periodic frame and set the electronic grid and k points for the
expanded cell. Each displaced SCF must converge. The fixed-cell result
contains supercell Γ wavenumbers in cm⁻¹ and force constants in eV/Å².

These names exist on an extension built with the ``vib`` module
(``ATV_BUILD_VIB=ON``); on one built without it, importing this module raises
``MissingDomainError`` (an ``ImportError``) naming the flag.
"""

from __future__ import annotations

import numpy as np

from atomiverse._binding import _cpp, backend_type, require_domain
from atomiverse._phonon_thermodynamics import phonon_thermodynamics

require_domain(__name__, "vib")


def Hessian(
    temperature: float = 298.15,
    pressure: float = 1.01325,
    multiplicity: int = 1,
    symmetry_number: int = 1,
    frequency_tsv: str = "",
    mode_xyz_prefix: str = "",
    *,
    device: str = "cpu",
):
    """Compute molecular modes with a 0.001 Å displacement on CPU or CUDA.

    Set temperature in K, pressure in bar, spin multiplicity and rotational
    symmetry number for RRHO. Attach BondHarmonic, AngleHarmonic, PairLJCut
    or CoulLong plus KSpaceEwald. Pair terms require a NeighborList.
    Use run_from_cartesian(frame, hessian_ev_ang2) on either device for supplied
    symmetric float64 curvature in eV/Å². CPU also accepts every other bound
    force source, such as the semiempirical methods, and optional TSV and XYZ
    output paths. CUDA uses metal units. run(frame) preserves the frame and returns HessianResult.
    On CPU, use run_partial(frame) with atoms.fixed or tagged fixed_axes to hold the
    environment fixed. PartialHessianResult retains every mobile mode and
    leaves last_result() unchanged. No gas thermochemistry applies.
    The first run() or run_partial() that builds the force plan locks the
    setters even if mask validation later fails. run_from_cartesian() alone
    leaves them available.
    Both molecular paths provide reduced_masses (amu) and signed force_constants (eV/Å²)
    for unit Cartesian displacements in frequency order, including zero and
    unstable modes. Both arrays are empty for a lone atom. Values in a
    degenerate subspace depend on the chosen basis. The masses come from
    atomic_number (Z = 1–42, 44–60, 62–83 or 90–92). The mass column is ignored.
    Both molecular paths provide result.cv_tot and result.cp_tot in Hartree/K per molecule at the
    configured positive temperature. Use result.heat_capacities(temperature) to vary it.
    """
    native = backend_type(device, "Hessian", "_CudaHessian")
    if device == "cuda":
        if frequency_tsv or mode_xyz_prefix:
            raise ValueError("CUDA Hessian does not support frequency_tsv or mode_xyz_prefix")
        return native(temperature, pressure, multiplicity, symmetry_number)
    return native(temperature, pressure, multiplicity, symmetry_number, frequency_tsv, mode_xyz_prefix)


#: Result of either Hessian method — ``cpu::vib::HessianResult``: wavenumbers
#: [cm^-1], Cartesian Hessian [eV/A^2], normal modes, and rigid-rotor /
#: harmonic-oscillator (RRHO) thermochemistry [Hartree, Hartree/K] taken
#: relative to an electronic energy of zero.
HessianResult = _cpp.HessianResult
PartialHessianResult = _cpp.PartialHessianResult
ir_intensities = _cpp.ir_intensities


def _reduced_masses(modes: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Reciprocal squared lengths of the unweighted columns, in amu."""
    columns = modes.reshape(masses.size, 3, modes.shape[1])
    return 1.0 / np.einsum("iaj,iaj,i->j", columns, columns, 1.0 / masses, optimize=False)


def _force_constants(result: HessianResult, au_to_cm: float, curvature_to_au: float) -> np.ndarray:
    """Undo the signed square root and mass weighting to recover eV/Å²."""
    frequency = result.frequencies / au_to_cm
    return result.reduced_masses * frequency * np.abs(frequency) / curvature_to_au


Phonon = _cpp.Phonon
PhononResult = _cpp.PhononResult
PhononDispersion = _cpp.PhononDispersion
PhononDispersionResult = _cpp.PhononDispersionResult

__all__ = [
    "Hessian",
    "HessianResult",
    "PartialHessianResult",
    "Phonon",
    "PhononDispersion",
    "PhononDispersionResult",
    "PhononResult",
    "ir_intensities",
    "phonon_thermodynamics",
]
