"""Periodic plane-wave DFT with immutable norm-conserving potentials.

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
    pw = PW(potentials=[potential], ecut_ry=12.0, xc="PBEsol", rounded_pw92=True)
    pw.set_grid((40, 40, 40))
    pw.set_smearing("fermi_dirac", width_ry=0.02)  # Ry
    pw.set_extra_bands(2)
    pw.set_mixing(0.2)
    pw.set_max_iter(200)
    pw.set_convergence(1e-9)
    forces = pw.calc_forces(frame)
    if not pw.last_result.converged:
        raise RuntimeError("PW did not converge")
    stress = pw.calc_stress(frame)
    print(pw.last_result.energy_ha, forces, stress)

Shift the first and third axes by half a mesh step on the next solve.
The keyword-only offsets replace ordinary centering. Each flag is 0 or 1::

    import atomiverse as atv

    pw.set_k_points(atv.pw.MonkhorstPack((2, 2, 3), offsets=(1, 0, 1)))
    points, weights = pw.k_points.sample()
    assert len(points) == 6  # time reversal combines opposite points

Set ``rounded_pw92=True`` at construction for the published
rounding of PW92 correlation in the PBE family and ``xc="PW86PBE"``.
For closed-shell PBE this also omits gradient corrections on the FFT grid
where the squared total density gradient is at most 1e-10 Bohr⁻⁸.
The default uses higher-precision coefficients except for
spin-polarized first-order Methfessel–Paxton (MP1) calculations with
PBE, PBEsol, RevPBE or RPBE. Those use the published rounding regardless of
``rounded_pw92``. For these four functionals, rounding also retains signed
density samples and clips local polarization with fixed or Gaussian spin
occupations. This matters when the minority channel contains only a
Fourier-truncated core density. PW86PBE accepts coefficient rounding but
still projects negative spin densities to zero. Other functionals reject
this option.

With unchanged geometry and settings these calls share one SCF. Use
``pw.calc_energy(frame)`` for energy alone. The energy includes the entropy term
``e_entropy`` (−TS in Ry). Read ``n_dn`` directly for the spin-down
population, including signed MP1 tails. For collinear smearing,
``scf_occupations`` holds the unweighted last iterate in spin, k point,
band order. Stress is compression-positive in xx, yy, zz,
xy, xz, yz order. Multiply by the volume in Å³ to obtain the extensive
virial in ``frame.meta["stress"]`` (eV). BLYP uses analytic stress for
fixed, Fermi–Dirac, Gaussian and MP1 occupations. With
``set_spin(True, multiplicity=m)``, fixed occupations enforce a spin
imbalance of ``m - 1``. For smearing, this imbalance seeds the calculation
and both spin channels share one chemical potential.

To include periodic Grimme D2 with PBE on the same frame::

    from atomiverse.pw import D2, MonkhorstPack

    pw = PW(potentials=[potential], ecut_ry=15.0, dispersion=D2())
    pw.set_k_points(MonkhorstPack((2, 2, 2), gamma_centered=True))
    result = pw.calc_energy(frame)

CudaPW requires CUDA 12.4+. It takes fixed
occupations or ``set_smearing("fermi_dirac")``, closed-shell or spin-polarized, on
any k mesh. CUDA TS requires standalone restricted Gamma calculations
with Fermi–Dirac occupations.

Use ``dispersion=TS()`` with PBE and norm-conserving UPF atomic densities
(H through Ar). PW accepts fixed or Fermi–Dirac occupations on any supported
k mesh, restricted or collinear. TS uses the total valence density, and
both spin channels see the same dispersion potential. PWResult
includes the explicit correction in ``ts_energy_ha``, site volumes in Bohr³
in ``ts_volumes`` and dimensionless effective/free ratios in ``ts_ratios``.

Omit ``dispersion`` for no correction. ``D2(scale=0.75, cutoff_bohr=200)``
uses PBE's s6 and the inclusive image cutoff in Bohr. Optional ``elements``
maps atomic numbers to (C6 in Ry Bohr⁶, radius in Bohr) overrides.

``UpfPseudopotential(path)`` reads a scalar NC UPF once and checks its element,
valence and physical channels. Use ``CoulombIon(atomic_number=1)`` for a bare
proton in a neutral periodic cell. It has no radial grid, projectors or core
correction. Its potential is −Z/r with zero cell average. Increase both
cutoffs to check convergence at the nuclear cusp.
To use multiple providers for one element, set ``atoms.pw_species`` to a
``uint64`` column of zero-based indices into ``potentials``. Each selected
provider must match the atom's ``atomic_number``. Without this column, supply
exactly one provider for each atomic number in the frame.
Scalar XML UPFs support nonlinear core correction when core_correction is true
and PP_NLCC supplies the radial core density. Positional UPF v1 cores, USPP,
PAW and spin-orbit potentials are refused by the NC provider.

Use ``PawPseudopotential(path)`` for scalar PBE UPF v2 PAW datasets with
resolved augmentation and full partial waves. Use PAW providers throughout
the cell. Restricted ``calc_energy`` accepts fixed or Fermi-Dirac occupations
without dispersion. On ``PWResult``, ``paw_terms_ha`` holds signed Hartree AE,
Hartree PS, XC AE and XC PS terms. Their sum is ``paw_energy_ha``. Forces,
stress and frozen-Hamiltonian analyses are unavailable for PAW.

Phonons exclude NLCC and Grimme D2. Use ``phonon = DfptPhonon()`` and
``phonon.set_q((0.13, 0.21, 0.0))`` for fractional reciprocal coordinates
(default Gamma). Call ``phonon.compute(pw, frame)``
for signed frequencies in cm⁻¹ and Cartesian force constants in eV/Å².
Direct finite q requires LDA. GGA requires Gamma or a folded supercell.
Each supercell image retains the primitive ``atoms.pw_species`` slots.
For a supercell of N copies, set the grid and mesh for that cell and use
fixed multiplicity ``1 + N * (primitive_multiplicity - 1)``. Restore primitive
settings for direct q. Finite q requires fixed occupations. Gamma (all
components below 1e-14 in magnitude) also accepts restricted ``gaussian``
or ``methfessel_paxton`` (orders 1–3). Converge ``set_extra_bands`` at the chosen width in Ry.

Frame positions and forces use Angstrom and eV/Angstrom; PWResult energies use
Ry (``energy``) and Ha (``energy_ha``). ``calc_energy`` preserves force columns;
``calc_forces`` overwrites them. ``calc_stress`` returns mechanical stress in
eV/A^3. The ``set_*`` methods tune the SCF; properties of the same name as the
value report it. Mount the method with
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
PawPseudopotential = _cpp.PawPseudopotential
PeriodicWannier = _cpp.PeriodicWannier
PeriodicWannierResult = _cpp.PeriodicWannierResult
BerryPolarization = _cpp.BerryPolarization
BerryPolarizationResult = _cpp.BerryPolarizationResult
NormConservingPotential = _cpp.NormConservingPotential
CoulombIon = _cpp.CoulombIon
GthPseudopotential = _cpp.GthPseudopotential
UpfPseudopotential = _cpp.UpfPseudopotential
ProjectedBands = _cpp.ProjectedBands
ProjectedBandsResult = _cpp.ProjectedBandsResult
Bands = _cpp.Bands
BandsResult = _cpp.BandsResult
Dos = _cpp.Dos
DosResult = _cpp.DosResult
MonkhorstPack = _cpp.MonkhorstPack
__all__ = [
    "D2",
    "PW",
    "TS",
    "Bands",
    "BandsResult",
    "BerryPolarization",
    "BerryPolarizationResult",
    "CoulombIon",
    "DfptPhonon",
    "DfptPhononResult",
    "Dos",
    "DosResult",
    "GthPseudopotential",
    "MonkhorstPack",
    "NormConservingPotential",
    "PWResult",
    "PawPseudopotential",
    "PeriodicWannier",
    "PeriodicWannierResult",
    "ProjectedBands",
    "ProjectedBandsResult",
    "UpfPseudopotential",
]
if hasattr(_cpp, "CudaPW"):
    CudaPW = _cpp.CudaPW
    __all__.append("CudaPW")
