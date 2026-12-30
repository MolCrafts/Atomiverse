"""Pair (non-bonded) potentials — ``cpu/potentials/`` pair styles.

:data:`PimInducedDipole` solves for all induced dipoles together using the
neighbor pairs inside the cutoff. Its polarization energy is many-body.

A pairwise additive style gives the energy of one pair of atoms as a function of their
separation ``r``; the total is the sum over all pairs. Every style here is
*truncated* at a cutoff ``r_c`` [length] — pairs farther apart are skipped — which
is what keeps the sum affordable at scale and is defensible because these
interactions are short-ranged. ``r_c`` is an explicit constructor argument
except for :data:`Table`, which defaults to the last radius, :data:`WCA` and :data:`LJCubic`,
which derive it from σ, and :data:`LJExpand`,
which adds delta to the nominal cutoff.

Except for :data:`LJExpand`, whose shift can leave a jump,
a style with an energy-only shift subtracts the
constant ``U(r_c)`` from the energy of every pair it does count, so the energy
reaches zero *continuously* at ``r_c`` instead of stepping there. A constant
has zero derivative, so the force is untouched — which means the *force* still
steps at ``r_c`` for most styles, and that discontinuity is a slow source of
energy drift in a long run. :data:`LJCubic` joins a cubic energy tail to bring
the force to zero. :data:`LJSFDipoleSF` subtracts a tangent from the LJ and
multipole energies to bring forces and torques to zero. :data:`LJSmooth` brings the force and its slope to zero
over a shell of positive width. :data:`WCA` cuts exactly at the Lennard-Jones minimum,
where the force is already zero, and :data:`Dpd`'s weight ``1 − r/r_c``
vanishes there on its own.
"""

from atomiverse._binding import _cpp

#: AIM/DAIM short-range potential and its atomic-unit self, ligand and radial coefficients.
AsphericalIon = _cpp.AsphericalIon
DipolarShape = _cpp.DipolarShape
IonLigand = _cpp.IonLigand
IonRadial = _cpp.IonRadial

#: One Lennard-Jones type-pair row — ``ATV::LJTypeCoeff(type_i, type_j,
#: epsilon [energy], sigma [length], cutoff=None [length])``. Types are the frame's per-atom type values. An unset
#: ``cutoff`` on a listed row uses the style's default. :data:`LJCubic` requires it unset.
LJTypeCoeff = _cpp.LJTypeCoeff

#: One force-shifted r⁻⁴ attraction row — ``ATV::R4TypeCoeff(type_i, type_j,
#: strength [energy], sigma [length], cutoff [length])``:
#: U(r) = −S [ (σ/r)⁴ − (σ/r_c)⁴ + 4 (σ/r_c)⁴ (r/r_c − 1) ] for r < r_c,
#: else 0, so U and F both vanish at r_c. S > 0 attracts (e.g. a Li⁺–ether
#: oxygen solvation well in a coarse-grained polymer electrolyte). A pair
#: without a row has none.
R4TypeCoeff = _cpp.R4TypeCoeff

#: Lennard-Jones 12-6, shifted to zero at each pair's cutoff by default — two
#: forms:
#:
#: * ``LJCut(epsilon [energy], sigma [length], cutoff [length], s12=1, s13=1, s14=1,
#:   energy_shift=True)`` — one ε/σ for every pair
#:   (``cpu::PairLJCut(epsilon, sigma, cutoff)``);
#: * ``LJCut(coeffs, cutoff [length], s12=1, s13=1, s14=1, energy_shift=True,
#:   mix="arithmetic")`` accepts :data:`LJTypeCoeff` rows. The read-only
#:   ``mix`` selects Lorentz–Berthelot (``"arithmetic"``), geometric means
#:   (``"geometric"``) or Waldman–Hagler (``"sixthpower"``). Unlisted pairs
#:   mix σ and cutoff separately. An explicit row overrides all three
#:   parameters. A type with no diagonal has no LJ site in unlisted pairs. ``cutoff`` is the
#:   default for rows that name none; the neighbor list must cover the
#:   largest per-pair cutoff.
#:
#: ``s12``, ``s13``, ``s14`` are the 1-2 / 1-3 / 1-4 weights (fractional
#: weights such as Amber 0/0/½ on both backends; on CUDA a fractional weight
#: needs a single GPU). ``energy_shift`` shifts the energy to zero
#: at the cutoff (default on). Setters:
#: ``.set_r4_attraction([R4TypeCoeff, ...])`` (per-type form only) adds the
#: r⁻⁴ term in the same pair walk, scaled by the same weight;
#: ``.set_type_coeff(LJTypeCoeff)`` (per-type form only) adds or overrides
#: one row; ``.set_tail_correction(on)`` adds the analytic tail
#: energy and pressure (default off). The task codec stores every
#: field.
LJCut = _cpp.PairLJCut

#: Fused typed Lennard-Jones + Ewald real-space Coulomb —
#: ``LJCutCoulLong(coeffs, alpha [1/length], cutoff [length], mix="arithmetic")``.
#: The read-only ``mix`` selects the same rule for :data:`LJTypeCoeff` rows as
#: :data:`LJCut`. Coulomb uses ``cutoff`` and each LJ pair uses its own cutoff.
#: Install a reciprocal solver such as ``KSpaceEwald`` at the same
#: ``alpha``, and a per-atom ``charge`` column. Setters:
#: ``set_special_bonds(lj12, lj13, lj14, c12, c13,
#: c14)``, ``set_special_bonds_amber()`` (the default: LJ 0/0/½, Coulomb
#: 0/0/⅚), ``set_energy_shift(on)`` (default on), ``set_r4_attraction(rows)`` (scaled by the LJ special weight),
#: ``set_type_coeff(row)`` (add or override one :data:`LJTypeCoeff` row),
#: ``set_tail_correction(on)`` (each pair at its own LJ
#: cutoff; default off). On CUDA, a pair whose nearest bond-graph
#: shell has weights ≠ (1, 1) is an exception evaluated in a sparse pass with
#: each pair's cutoffs (LJ inside the pair's LJ cutoff, Coulomb correction
#: inside the Coulomb cutoff).
LJCutCoulLong = _cpp.PairLJCutCoulLong

#: Independent soft-core couplings and derivatives per unordered type pair.
LJCutSoft = _cpp.PairLJCutSoft

#: Implicit M site for local Evaluate. See PairLJCutTip4pCut for tag requirements.
LJCutTip4pCut = _cpp.PairLJCutTip4pCut
LJCutTip4pLong = _cpp.PairLJCutTip4pLong

#: Fixed permanent point moments and LJ interactions with independent cutoffs.
LJDipoleCut = _cpp.PairLJDipoleCut

#: Force-shifted LJ and permanent point moments with independent cutoffs.
LJSFDipoleSF = _cpp.PairLJSFDipoleSF

#: LJ at r − delta, with physical cutoff cutoff + delta.
LJExpand = _cpp.PairLJExpand
#: Uniform LJ with a cubic radial force from inner to cutoff. Energy shift defaults to off.
LJSmooth = _cpp.PairLJSmooth

#: Use LJCubic(epsilon, sigma) or LJCubic(coeffs) with LJTypeCoeff rows.
#: Missing crosses use geometric means. The read-only cutoff is the largest
#: pair radius. Set special=(s12, s13, s14) for bonded weights.
LJCubic = _cpp.PairLJCubic

#: Damped shifted force Coulomb with polynomial screening and self energy.
CoulDSF = _cpp.PairCoulDSF
#: Hard-cut electrostatics between Slater charge distributions.
CoulSlaterCut = _cpp.PairCoulSlaterCut
#: Wolf Coulomb with independent energy and force shifts and self energy.
CoulWolf = _cpp.PairCoulWolf

#: Truncated Coulomb — ``cpu::PairCoulCut(cutoff [length], s12=1, s13=1, s14=1,
#: coulomb=None)``; ``None`` is the run's Coulomb constant (real 332.06371,
#: metal 14.399645, lj 1), and an explicit value is the Coulomb constant a
#: force field states (folded with its dielectric). The bare
#: ``q_i q_j / r`` sum over the neighbor list, hard-cut at ``cutoff``; needs
#: no reciprocal-space partner, so it is the whole electrostatic model of
#: the run that installs it. Needs a ``NeighborList`` built with a cutoff at
#: least as large. Charges come from the frame's per-atom ``charge``
#: column [e]; a frame without that column is rejected by ``run()`` rather
#: than read as neutral. The Ewald-split styles — accurate periodic
#: electrostatics, at the cost of a matched pair of components — live in
#: :mod:`atomiverse.longrange`.
CoulCut = _cpp.PairCoulCut

#: Short-range well -A exp(-B r²), with signed amplitude and positive B.
Gauss = _cpp.PairGauss

#: Fixed Gaussian and point charges for Evaluate, with optional self energy.
GaussianCoul = _cpp.PairGaussianCoul

#: Self-consistent polarization for Evaluate and MD. Supply cutoff [length]
#: and alpha_by_type [length³]. Add permanent charge interactions separately.
PimInducedDipole = _cpp.PimInducedDipole

#: Improved Lennard-Jones well with exponent beta + alpha (r/rm)².
#: Supply alpha, beta, gamma, rm, epsilon, cutoff or a complete type table and cutoff.
LJPirani = _cpp.PairLJPirani

#: Normalized Mie well. Use MieCut(epsilon, sigma, n, m, cutoff) or
#: MieCut(coeffs, cutoff, mix="geometric") with a covering NeighborList.
MieCut = _cpp.PairMieCut

#: SDK 9–6 with explicit cross coefficients and optional energy shift.
SDK = _cpp.PairSDK
#: Integrated Lennard-Jones spheres and points with explicit cross coefficients.
Colloid = _cpp.PairColloid
#: Additive explicit three-body water correction for consecutive O,H,H tags.
E3B = _cpp.PairE3B

#: LocalDensity(windows) sums tabulated site energies over type-selective neighbor densities.
LocalDensity = _cpp.PairLocalDensity
#: Linear or cubic spline lookup of energy and F/r on a squared-distance grid.
Table = _cpp.PairTable
#: Ordered triplet grids with nearest-sample energy and six independent force coefficients.
ThreeBodyTable = _cpp.ThreeBodyTable

#: Scaled Uhlenbeck–Ford reference fluid with a strict cutoff.
UhlenbeckFord = _cpp.PairUhlenbeckFord

#: Morse V = D(1 − e^{−α(r − r₀)})², shifted at the cutoff —
#: ``cpu::PairMorse(D [energy], alpha [1/length], r0 [length], cutoff [length])``. Install a neighbor
#: list covering the cutoff for bulk systems.
Morse = _cpp.PairMorse

#: Morse well with the tangent subtracted at each cutoff. Supply D, alpha, r0 and cutoff
#: or a complete table of zero-based type pairs and a default cutoff.
MorseSmoothLinear = _cpp.PairMorseSmoothLinear

#: Buckingham U = A e^{−r/ρ} − C/r⁶, shifted at the cutoff —
#: ``cpu::PairBuck(A [energy], rho [length], C [energy·length⁶],
#: cutoff [length])``. Single-type. The Born-Mayer wall is finite while −C/r⁶ is
#: not, so this form collapses attractively as r → 0; :data:`Born` adds the
#: +D/r⁸ term that cures it.
Buck = _cpp.PairBuck

#: Buffered 14-7 on bonded reduced sites, with cubic-mean and HHG mixing.
Buffered147 = _cpp.PairBuffered147

#: Born-Mayer-Huggins U = A e^{(σ−r)/ρ} − C/r⁶ + D/r⁸, shifted at the cutoff —
#: ``cpu::PairBorn``. The Fumi-Tosi
#: short-range half of a molten-salt model; the Coulomb term is a separate
#: evaluator.
#:
#: Constructed from parallel sequences, one entry per table row:
#: ``Born(type_i, type_j, A [energy], rho [length], sigma [length], C [energy·length⁶], D [energy·length⁸],
#: cutoff [length])`` — the seven sequences are one table seen column-wise and must
#: share a length, checked when the evaluator is installed rather than here.
#: The type keys are FORCE-FIELD TYPES: the frame's ``atoms.type_id`` column
#: (u64), not ``atomic_number`` (the species). A frame without ``type_id``
#: is refused with a how-to. Every interacting pair
#: must be listed and unlisted pairs do not interact — Fumi-Tosi parameters
#: are not Lorentz-Berthelot, so there is no mixing rule to fall back on.
Born = _cpp.PairBorn

#: Bomont–Bretonnet exponential repulsion and Gaussian well with a common cutoff.
BornGauss = _cpp.PairBornGauss

#: Screened Coulomb (Yukawa) U = A e^{−κr}/r, shifted at the cutoff —
#: ``cpu::PairYukawa(A [eV·Å], kappa [1/length], cutoff [length])``. Reads no per-atom
#: ``charge`` column: A is the whole interaction strength, which makes this a
#: colloid / screened-plasma model rather than an electrostatic one. For real
#: charges use :data:`CoulCut` or :mod:`atomiverse.longrange`.
Yukawa = _cpp.PairYukawa
#: Screened nuclear repulsion. ZBL(inner, outer) reads atoms.atomic_number.
ZBL = _cpp.PairZBL

#: Weeks-Chandler-Andersen — LJ 12-6 cut and shifted at r_c = 2^{1/6}σ, so
#: U(r_c) = F(r_c) = 0 and the style is purely repulsive.
#: ``cpu::PairWCA(epsilon [energy], sigma [length])`` takes NO cutoff: it is derived
#: from σ, not chosen, and beyond it the contribution is exactly zero.
WCA = _cpp.PairWCA

#: One-leg Beutler LJ. Supply epsilon [energy], sigma and cutoff [length],
#: then dimensionless alpha=0.5, p=1 and lambda_=1. Change it with
#: set_lambda(value) between local MD or Evaluate runs. dU_dlambda() returns the last successful run's
#: extensive derivative in run energy units. For p < 1, lambda_ must be < 1.
#: With cross_only=True, only unlike atoms.group_mask labels (1 and 2)
#: couple. Within either group interactions stay hard at all couplings.
LJSoft = _cpp.PairLJSoft

#: One-leg Beutler Coulomb. Supply cutoff and sigma_c [length], then
#: dimensionless alpha=0.5, p=1 and lambda_=1. Requires atoms.charge.
#: cross_only, set_lambda() and dU_dlambda() follow the same rules as LJSoft.
CoulSoft = _cpp.PairCoulSoft

#: Single-amplitude pair evaluator. See ``potentials.pair.Dpd`` for units and thermostat semantics.
Dpd = _cpp.PairDpd

__all__ = [
    "E3B",
    "SDK",
    "WCA",
    "ZBL",
    "AsphericalIon",
    "Born",
    "BornGauss",
    "Buck",
    "Buffered147",
    "Colloid",
    "CoulCut",
    "CoulDSF",
    "CoulSlaterCut",
    "CoulSoft",
    "CoulWolf",
    "DipolarShape",
    "Dpd",
    "Gauss",
    "GaussianCoul",
    "IonLigand",
    "IonRadial",
    "LJCubic",
    "LJCut",
    "LJCutCoulLong",
    "LJCutSoft",
    "LJCutTip4pCut",
    "LJCutTip4pLong",
    "LJDipoleCut",
    "LJExpand",
    "LJPirani",
    "LJSFDipoleSF",
    "LJSmooth",
    "LJSoft",
    "LJTypeCoeff",
    "LocalDensity",
    "MieCut",
    "Morse",
    "MorseSmoothLinear",
    "PimInducedDipole",
    "R4TypeCoeff",
    "Table",
    "ThreeBodyTable",
    "UhlenbeckFord",
    "Yukawa",
]

if hasattr(_cpp, "PairLJClass2CoulLong"):
    LJClass2CoulLong = _cpp.PairLJClass2CoulLong
    __all__.append("LJClass2CoulLong")
    LJClass2Soft = _cpp.PairLJClass2Soft
    __all__.append("LJClass2Soft")
