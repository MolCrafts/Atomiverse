/// @file cpu/gpw/gpw.h
/// @brief Concrete GPW (Gaussian and Plane Waves) DFT method — Driver node.
///
/// `GpwDft` is a `cpu::Driver<gpw::Phase>` (KS self-consistency loop node),
/// structurally parallel to `cpu::scf::MeanFieldMethod` / `cpu::pw::PW`. The Kohn-Sham
/// problem is solved in the contracted Gaussian AO basis (small dense generalized
/// eigenproblem H C = S C ε), while the Hartree + XC + long-range local
/// pseudopotential are evaluated on a uniform real-space grid (collocate / FFT
/// Poisson / integrate). It reuses only shared *physics/algebra* from public
/// headers — `cpu::linalg` (generalized eigensolve, density build) and
/// `cpu::xc` (`evaluate_xc`) — never another domain's `internal`.
///
/// Scope: closed-shell (RKS, `n_occ`) at Γ **or** on a Monkhorst-Pack k mesh
/// (`set_k_points`; complex Bloch matrices per k, k-summed
/// density), optional **metallic occupation smearing** (Fermi–Dirac /
/// Methfessel–Paxton; multi-k RKS DIIS **and** OT, including OT+DFT+U+smear;
/// Mermin free energy), and unrestricted (UKS, `n_alpha`/`n_beta` with PADE
/// LSD or PBE/PBEsol GGA) at Γ **or** on the same k mesh (collinear dual
/// H_k, spin-resolved density/XC; multi-k UKS + FD/MP smear productized
/// (DIIS **and** OT); multi-k UKS OT+DFT+U product for integer occ **and**
/// for metallic smear — joint free-energy OT+U+smear). Periodic electrostatics use
/// GTH Gaussian cores and a uniform background for charged cells.
/// Analytic forces cover Γ RKS/UKS and multi-k RKS/UKS (`gpw_forces_from_scf`).
/// Analytic cell stress covers Γ RKS/UKS, multi-k RKS/UKS, and Dudarev DFT+U on Γ and
/// multi-k (`GpwDft::calc_stress` via fixed-\(P_k^\sigma\) + BZ-averaged \(E_U\)).
#pragma once
#include "atomiverse/cpu/scf/xdm.h"

#include <array>
#include <complex>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/g0w0.h" // G0W0Result
#include "atomiverse/cpu/gpw/gapw_augmentation.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h" // GaussianBasis
#include "atomiverse/cpu/gpw/gpw_parameters.h"
#include "atomiverse/cpu/gpw/gth_potential.h"     // GthPotential, GthNonlocalChannel
#include "atomiverse/cpu/gpw/internal/gpw_atom.h" // internal::GpwAtom
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"
#include "atomiverse/cpu/gpw/mp2.h" // Mp2Result
#include "atomiverse/cpu/gpw/rpa.h" // RpaResult
#include "atomiverse/cpu/gpw/stages/density_stage.h"
#include "atomiverse/cpu/gpw/stages/diagonalize_stage.h"
#include "atomiverse/cpu/gpw/stages/gpw_converged.h"
#include "atomiverse/cpu/gpw/stages/ks_build_stage.h"
#include "atomiverse/cpu/gpw/stages/mix_stage.h"
#include "atomiverse/cpu/linalg/matrix.h" // RealMatrix
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/energy_result.h"
#include "atomiverse/electronic/smearing.h"
#include "atomiverse/molpy.hpp"

namespace ATV::cpu::gpw
{

namespace internal
{
struct BlochGuess;
struct GammaGuess;
struct GpwGeometry;
} // namespace internal

/// @brief Final unscaled net occupations in contracted AO order.
struct PlusUOccupation
{
    int atom;                 ///< Zero-based Frame row.
    int l;                    ///< Shell angular momentum.
    linalg::RealMatrix alpha; ///< Alpha occupations [electrons].
    linalg::RealMatrix beta;  ///< Beta occupations [electrons].
};

/// @brief GPW SCF result or isolated frozen GAPW correction.
/// For GAPW, energy_ha is the selected one-center sum alone. No SCF was run.
struct GpwResult : ATV::electronic::EnergyResult
{
    /// @brief Count doubly occupied Bloch orbitals from fixed RKS coefficients.
    /// @return Column counts in mesh order, empty for Γ-only, UKS or smearing.
    /// @throws std::logic_error if the orbital dimensions disagree.
    [[nodiscard]] std::vector<std::size_t> fixed_rks_columns() const;

    /// @brief Frozen PBE energies and primitive potentials in atom order, empty for Hartree and GPW.
    std::vector<GapwXcCenter> xc_centers;
    std::vector<GapwCenter> gapw_centers; ///< Frozen populations and Hartree terms, empty for PBE XC and GPW.
    double e_kinetic = 0.0;               ///< Tr(P T)  (RKS: closed P; UKS: Tr((Pα+Pβ)T)).
    double e_loc_sr = 0.0;                ///< Tr(P V_loc^sr).
    double e_nonlocal = 0.0;              ///< Tr(P V_nl).
    double e_es = 0.0;                    ///< total electrostatic (Hartree + e-ion-lr + ion-ion).
    double e_xc = 0.0;                    ///< XC energy.
    double e_disp = 0.0; ///< DFT-D2/D3/D4/TS/MBD/XDM/vdW-DF/DF2/rVV10/VV10 dispersion [Hartree] (0 when off).
    /// @brief Fine mesh dimensions (x,y,z), absent unless original VV10 was requested.
    std::optional<std::array<std::size_t, 3>> vv10_shape;
    /// @brief Final total valence density [electrons/Bohr³], z fastest. Empty without VV10.
    std::vector<double> vv10_density;
    /// @brief Functional derivative [Hartree] on the same mesh, z fastest. Empty without VV10.
    std::vector<double> vv10_potential;
    /// @brief Fermi level \(\mu\) [Hartree] when metallic smearing is on (0 if fixed occ).
    double e_fermi = 0.0;
    /// @brief Entropy contribution \(-\sigma S\) [Hartree] folded into free energy (0 if fixed).
    double e_entropy = 0.0;
    /// @brief \(\sum_{k,b} w_k f_{kb}\) electron count after occupation fill.
    double n_elec_occ = 0.0;
    /// @brief Hirshfeld volume ratios \(V/V_{\mathrm{free}}\) when
    ///        the dispersion uses them (empty for free-atom TS/MBD).
    std::vector<double> volume_ratios;
    /// @brief Density-derived XDM atoms in Frame order (atomic units), otherwise empty.
    std::vector<scf::XDM::Atom> xdm_atoms;
    /// @brief Query density-derived XDM coefficients, including the diagonal.
    /// @param i First Frame row.
    /// @param j Second Frame row.
    /// @return Coefficients and damped radius in atomic units.
    [[nodiscard]] scf::XDM::Pair xdm_pair(std::size_t i, std::size_t j) const;
    double e_dftu = 0.0; ///< Dudarev DFT+U energy [Hartree] (0 without DFT+U).
    /// @brief Net blocks for active shells in atom then input order.
    std::vector<PlusUOccupation> plus_u_occupations;
    /// @name k-point sampling payload (populated by multi-k RKS or multi-k UKS;
    /// empty for pure Γ runs). One entry per sampled k.
    /// @{
    std::vector<std::array<double, 3>> k_frac; ///< fractional k coordinates.
    std::vector<double> k_weights;             ///< quadrature weights (Σ = 1).
    /// @brief Band energies per k [Hartree], ascending; one vector per k
    ///        (length = linearly independent basis directions at that k).
    ///        Multi-k UKS: α channel; β bands live in `eps_k_beta`.
    std::vector<std::vector<double>> eps_k;
    /// @brief Multi-k UKS β band energies per k [Hartree] (empty for RKS / Γ).
    std::vector<std::vector<double>> eps_k_beta;
    /// @brief Complex Bloch MO coefficients per k (nb × m_k, columns =
    ///        orbitals, ascending energy). Empty for Γ runs. Multi-k RKS
    ///        and multi-k UKS α. Required for multi-k `GpwDft::mp2`
    ///        (closed-shell and unrestricted).
    std::vector<linalg::CplxMatrix> C_k;
    /// @brief Multi-k UKS β full Bloch MO coefficients per k (nb × m_k;
    ///        empty for RKS / Γ). Paired with `eps_k_beta`; virtual columns
    ///        feed multi-k UMP2.
    std::vector<linalg::CplxMatrix> C_k_beta;
    /// @brief Total sampled k-points after mesh / TR fold / explicit list.
    int n_kpts = 0;
    /// @brief k-points owned by this MPI rank under round-robin
    ///        (`ik = rank; ik < n_kpts; ik += nprocs`). Equals `n_kpts` when
    ///        MPI is inactive or `nprocs == 1`.
    int n_kpts_local = 0;
    /// @brief Occupied MO coefficients per k (k-path only): each entry is a
    ///        row-major complex matrix of shape `nb × n_occ` (RKS) or
    ///        `nb × n_alpha` (UKS α). Empty for pure Γ. Used by
    ///        `GpwDft::calc_forces` / `GpwDft::calc_stress` to rebuild \(P_k\) / \(W_k\)
    ///        on the **fixed-integer** path. Under metallic smearing the free-
    ///        energy force/stress path uses full `C_k` + `f_k` instead.
    std::vector<std::vector<std::complex<double>>> C_occ_k;
    /// @brief Multi-k UKS β occupied MOs per k: row-major `nb × n_beta`
    ///        (empty for RKS / Γ). Paired with `eps_k_beta`.
    std::vector<std::vector<std::complex<double>>> C_occ_k_beta;
    /// @brief Per-k band occupations after a metallic-smear SCF (empty when
    ///        there is no smearing). RKS: \(f_b\in[0,2]\) band form, length =
    ///        `eps_k[ik].size()`. Multi-k UKS α: \(f_b\in[0,1]\) spinor form;
    ///        β lives in `f_k_beta`. Free-energy forces/stress rebuild
    ///        \(P_k=\sum_b f_b\,c_b c_b^\dagger\),
    ///        \(W_k=\sum_b f_b\varepsilon_b\,c_b c_b^\dagger\).
    std::vector<std::vector<double>> f_k;
    /// @brief Multi-k UKS β band occupations per k (empty for RKS / fixed occ).
    std::vector<std::vector<double>> f_k_beta;
    /// @brief Multi-k complex densities \(P_k\) (nb × nb Hermitian) after a
    ///        converged k-path SCF — the XL-BOMD advance payload. RKS: total
    ///        closed-shell \(P_k\) (occ = 2 fixed, or fractional when smear).
    ///        UKS: α-spin \(P_k^\alpha\) (occ = 1 or fractional). Empty for
    ///        pure Γ runs.
    std::vector<linalg::CplxMatrix> P_k;
    /// @brief Multi-k UKS β-spin densities \(P_k^\beta\) (nb × nb Hermitian;
    ///        empty for RKS / Γ). Paired with `P_k` for dual-spin XL-BOMD.
    std::vector<linalg::CplxMatrix> P_k_beta;
    /// @}
    double s2 = 0.0; ///< ⟨S²⟩ (Löwdin; RKS → 0; UKS after convergence).
    /// @brief Mulliken spin populations m_A = Nα−Nβ [e] per atom (empty if RKS).
    std::vector<double> mulliken_spin;

    /// @name Converged wavefunction (populated on convergence; empty otherwise).
    /// RKS: `P == build_density_matrix(C, n_occ, ·, 2)` from the closed H.
    /// UKS: `C`/`P`/`eps` are α; `C_beta`/`P_beta`/`eps_beta` are β.
    /// @{
    linalg::RealMatrix C;         ///< MO coefficients α (or RKS), columns = orbitals.
    linalg::RealMatrix P;         ///< Density matrix α (or RKS closed-shell P).
    std::vector<double> eps;      ///< Orbital energies α (or RKS) [Hartree].
    linalg::RealMatrix C_beta;    ///< UKS β MO coefficients (empty for RKS).
    linalg::RealMatrix P_beta;    ///< UKS β density (empty for RKS).
    std::vector<double> eps_beta; ///< UKS β orbital energies (empty for RKS).
    /// @}
    /// @name Fixed-density KS evaluation payload (Car–Parrinello / linearized-XL path)
    /// Populated when `GpwDft::calc_energy` is called with `max_iter == 0` and a
    /// density guess — one collocate→Poisson→XC→integrate, no SCF. Empty
    /// after a normal multi-iteration SCF, except Γ overlap `S` below.
    /// RKS: `H_ks` only. UKS: `H_ks` is
    /// \(H_\alpha\), `H_ks_beta` is \(H_\beta\). Multi-k RKS fixed-density
    /// fills `H_ks_k` / `S_k` (size == `n_kpts`) instead of the Γ fields;
    /// multi-k UKS additionally fills `H_ks_k_beta`.
    /// @{
    linalg::RealMatrix H_ks;      ///< KS matrix H[P] / \(H_\alpha\) [Hartree] (nb × nb).
    linalg::RealMatrix H_ks_beta; ///< UKS \(H_\beta\) [Hartree] (empty for RKS).
    /// @brief Same-geometry Γ overlap (nb × nb), exported with C/P after
    /// normal or partial RKS/UKS SCF and for fixed-density evaluation.
    linalg::RealMatrix S;
    /// @brief Multi-k fixed-density KS matrices \(H_k\) [Hartree] (empty for Γ
    ///        / multi-iteration SCF). One Hermitian nb×nb per sampled k.
    ///        RKS: total. Multi-k UKS fixed-density: the α channel
    ///        \(H_k^\alpha\), paired with `H_ks_k_beta`.
    std::vector<linalg::CplxMatrix> H_ks_k;
    /// @brief Multi-k UKS β fixed-density KS matrices \(H_k^\beta\) [Hartree]
    ///        (empty for RKS / Γ / multi-iteration SCF). Size == `n_kpts`,
    ///        paired with `H_ks_k` — the dual-spin Bloch XL-BOMD/CPMD payload.
    std::vector<linalg::CplxMatrix> H_ks_k_beta;
    /// @brief Multi-k overlaps \(S_k\) at the evaluation geometry (empty for Γ
    ///        / multi-iteration SCF). Size == `n_kpts` with `H_ks_k`.
    std::vector<linalg::CplxMatrix> S_k;
    /// @}
};

/// @brief Concrete GPW DFT method — `cpu::Driver<gpw::Phase>` loop node.
///
/// Frame in / Frame out, same shape as `cpu::scf::RHF`:
///
/// @code{.cpp}
/// const auto element = molrs::Element::H;
/// std::vector<cpu::gpw::Kind> kinds;
/// kinds.emplace_back(element,
///                    cpu::gpw::GaussianBasis(element, "DZVP-MOLOPT-SR-GTH"),
///                    cpu::gpw::GthPotential(element, "GTH-PADE-q1"));
/// cpu::gpw::GpwDft dft(kinds, /*cutoff_ry=*/280.0, cpu::xc::XCType::PADE);
/// dft.build(frame);                  // fail-fast validation
/// dft.calc_energy(frame);            // eV on frame.meta[kEnergy]
/// dft.calc_forces(frame);            // eV/Å on kAtom_f*, eV on kEnergy
/// @endcode
///
/// Geometry (positions [Å], Z in `kAtom_atomic_number`, orthorhombic `box`) comes from
/// the Frame; per-element basis + GTH from `kinds()`; `GpwParameters` holds the
/// setters and getters of the algorithm. `build()` runs one-time fail-fast validation
/// (no-fallback); `calc_energy()` is re-entrant and rebuilds geometry-dependent
/// structures per call (grids, lattice images, S/T/Vpp — same policy as
/// `PW`). All **DIIS** / linear-mix self-consistency paths (Γ RKS, Γ UKS,
/// multi-k RKS, multi-k UKS) are owned as Driver stages (`ks_build → mix →
/// diagonalize → density → check`) with path-local stage Ops. OT uses the
/// same loop: KS/gradient measurement followed by the orbital update, with
/// bounded line-search kernels inside that update. Move-only.
///
/// **CUDA product freeze:** a full CUDA GPW method must present this same
/// public shape (`GpwParameters` + `build`/`calc_energy`/`last_result` + forces/stress family);
/// stage footholds under `cuda/gpw/internal/` compose under it and are never
/// the user API.
class GpwDft : public cpu::Driver<ATV::gpw::Phase>, public GpwParameters
{
  public:
    bool requires_full_frame() const override { return true; }
    /// Un-hide `cpu::Driver::build()` (Plan compile) alongside `build(frame)`.
    using cpu::Driver<ATV::gpw::Phase>::build;

    /// @brief Smooth GTH self-consistency or an isolated frozen one-center correction.
    enum class DensityTreatment
    {
        GPW,
        GAPW
    };

    /// @brief GPW method with the default multigrid (280 Ry and four levels).
    /// @param kinds One basis and GTH potential per element.
    /// @param xc Exchange–correlation functional.
    /// @throws std::invalid_argument for a functional GPW does not evaluate or
    ///         two kinds of one element.
    GpwDft(std::vector<Kind> kinds, xc::XCType xc);

    /// @brief GPW method on a chosen density grid.
    /// @param kinds One basis and GTH potential per element in the Frames to solve.
    /// @param cutoff_ry Density grid cutoff [Ry].
    /// @param xc Exchange–correlation functional.
    /// @param subgrid_cutoffs_ry Coarser grid cutoffs [Ry], descending from
    ///        @p cutoff_ry. Empty for a single grid.
    /// @param treatment For GAPW supply the frozen basis with set_gapw_augmentation before build.
    ///        The GTH basis, grid and functional do not enter the local correction.
    /// @throws std::invalid_argument as above, or when a cutoff is not finite
    ///         and > 0 or the subgrid cutoffs do not descend.
    GpwDft(std::vector<Kind> kinds, double cutoff_ry, xc::XCType xc, std::vector<double> subgrid_cutoffs_ry = {},
           DensityTreatment treatment = DensityTreatment::GPW);

    /// @brief Density calculation selected at construction.
    /// @return GPW for a smooth SCF or GAPW for frozen projections.
    [[nodiscard]] DensityTreatment density_treatment() const { return treatment_; }

    /// @brief Set the one-center basis and correction for frozen GAPW and invalidate the last build.
    /// @param kinds Species and primitive shells in atomic units.
    /// @param radial_points Gauss-Chebyshev node count.
    /// @param term Hartree by default, or restricted PBE XC with primitive potentials.
    void set_gapw_augmentation(std::vector<GapwKind> kinds, int radial_points = 160, GapwTerm term = GapwTerm::hartree);

    ~GpwDft() override;
    GpwDft(const GpwDft&) = delete;
    GpwDft& operator=(const GpwDft&) = delete;
    // NOLINTNEXTLINE(bugprone-exception-escape,*-noexcept-move-operations,performance-noexcept-move-constructor): a bound driver refuses the move
    GpwDft(GpwDft&&);
    GpwDft& operator=(GpwDft&&) = delete;

    /// @brief Net periodic cell charge in elementary charges, zero by default.
    using GpwParameters::charge;
    /// @brief Positive charge removes electrons. Periodic Poisson omits the zero mode.
    using GpwParameters::set_charge;

    /// @brief One-time fail-fast validation against a reference Frame.
    ///
    /// Frozen GAPW requires a tagged projection and a one-center basis instead of occupations.
    /// Smooth GPW reads the cell from `reference.box` (orthorhombic; Å → Bohr), maps
    /// every Z onto `kinds()`, and checks the spin counts or derives `n_occ()`
    /// from the valence count minus `charge()`.
    /// @param reference Frame the method will be run on (positions [Å], Z in
    ///        `kAtom_atomic_number`, orthorhombic `box` [Å]).
    /// @throws std::invalid_argument when the Frame is empty, a Z has no
    ///         `Kind`, the box is sheared, or a parameter combination is unsupported.
    ///         The electron count after subtracting `charge()` must be positive
    ///         and either even for a closed shell or equal to the UKS spin sum.
    void build(const Frame& reference);

    /// @brief Run the GPW SCF or evaluate the selected frozen GAPW correction.
    /// GAPW reads the gapw block and writes the isolated correction in Frame units.
    /// Use the const overload to preserve a total. No SCF reference is produced.
    /// Multi-k execution under initialized MPI is collective on MPI_COMM_WORLD:
    /// all world ranks must call with matching method/geometry and call ordering.
    /// Independent per-rank replicas and split-communicator execution are not
    /// supported yet; no execution communicator is inferred from a Frame.
    ///
    /// Re-entrant: geometry and cell are re-read from `frame` on every call,
    /// so a Frame whose atoms or box moved since `build()` is solved as is.
    /// Writes the total energy [eV] (Mermin free energy under smearing) to
    /// `frame.meta[kEnergy]`.
    /// @param frame Positions [Å], Z in `kAtom_atomic_number`, orthorhombic box [Å].
    /// @return The owned result of this run [Hartree] (valid until the next
    ///         `calc_energy()` / `calc_forces()`).
    /// @throws std::logic_error when called before `build()`.
    /// @throws std::invalid_argument when a Z has no `Kind` or the box is
    ///         sheared.
    GpwResult& calc_energy(Frame& frame);

    /// @brief Const-geometry SCF: as `calc_energy(Frame&)` but writes nothing to the
    ///        Frame (results on the returned `GpwResult` / `last_result()`).
    /// @param frame Positions [Å], Z in `kAtom_atomic_number`, orthorhombic box [Å].
    /// @return The owned result of this run [Hartree].
    /// @throws as `calc_energy(Frame&)`.
    GpwResult& calc_energy(const Frame& frame);

    /// @brief SCF + analytic ionic forces at the Frame's geometry.
    ///
    /// One SCF (as `calc_energy`), then Hellmann–Feynman + Pulay forces at the
    /// converged density (Γ/multi-k, RKS/UKS, smearing, DFT+U, dispersion as
    /// configured). Writes `kAtom_fx/fy/fz` [eV/Å] (overwritten, not
    /// accumulated) and `frame.meta[kEnergy]` [eV].
    /// @param frame Positions [Å], Z in `kAtom_atomic_number`, orthorhombic box [Å].
    /// @return The owned SCF result of this call [Hartree].
    /// @throws std::logic_error when called before `build()`.
    /// @throws std::runtime_error when the SCF did not converge (forces at an
    ///         unconverged density are not a gradient of anything).
    GpwResult& calc_forces(Frame& frame);

    /// @brief SCF + analytic cell stress at the Frame's geometry.
    ///
    /// One SCF, then Hellmann–Feynman central FD of the non-self-consistent
    /// energy at fixed \(P\) under orthorhombic diagonal strain (step
    /// `stress_strain_h`, axes `stress_axes`) at fixed fractional
    /// coordinates. Covers Γ RKS/UKS, multi-k RKS/UKS, metallic free-energy
    /// smearing, Dudarev DFT+U, and geometry-only dispersion rebuilt under
    /// strain. Off-diagonal shear is 0 (orthorhombic only). Sign:
    /// \(\sigma=-(1/\Omega)\partial E/\partial\varepsilon\). Writes the
    /// extensive virial \(W=\sigma\Omega\) [eV] to `frame.meta[kStress]`
    /// (overwritten) and the energy [eV] to `kEnergy`. Multi-SCF oracle:
    /// `gpw_stress_fd`.
    /// @param frame Positions [Å], Z in `kAtom_atomic_number`, orthorhombic box [Å].
    /// @return Voigt σ \((xx,yy,zz,xy,xz,yz)\) [eV/Å³].
    /// @throws std::logic_error when called before `build()`.
    /// @throws std::runtime_error when the SCF did not converge.
    std::array<double, 6> calc_stress(Frame& frame);

    /// @brief Display name in plan dumps and binding diagnostics.
    /// @return `"gpw"`.
    std::string_view name() const { return "gpw"; }
    /// @brief Energy source for an outer loop's validation.
    /// @return true.
    bool provides_energy() const override { return true; }
    /// @brief Force source for an outer loop's validation.
    /// @return Whether this method solves for orbitals.
    bool provides_force() const override { return treatment_ == DensityTreatment::GPW; }
    BigInt default_budget() const override { return max_iter(); }

    /// @brief Nested mount (Born–Oppenheimer): remember the parent Runtime
    ///        and validate the configuration against its Frame.
    /// @param rt Parent Runtime.
    void build_on(cpu::Runtime& rt) override;
    /// @brief One nested Born–Oppenheimer solve at the frame's geometry and
    ///        cell, warm-started from the previous converged density. DIIS
    ///        stages run on the parent Runtime; energy [eV], analytic forces
    ///        [eV/Å] (when the phase requests forces) and the virial σΩ [eV]
    ///        (when the plan consumes stress) are accumulated onto the frame.
    ///        Electronic propagators (CPMD, XL-BOMD, second-generation CP)
    ///        stay on `GPWEvaluator`.
    /// @param ctx Parent Context (requests read from `ctx.exec`).
    /// @param frame Parent Frame.
    /// @param budget Hard SCF cap (including OT polish), at most `max_iter`.
    ///        Zero is rejected unless `max_iter==0` selects the existing
    ///        warm fixed-density mode.
    /// @return SCF iterations.
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget) override;
    /// @brief Detach from the parent Runtime.
    /// @param rt Parent Runtime.
    void destroy_on(cpu::Runtime& rt) override;

    /// @brief Result of the most recent run, default-constructed before it.
    const GpwResult& last_result() const { return result_; }

    /// @brief Orthorhombic cell [Bohr] of the most recent `build()` / `calc_energy()`.
    const std::array<double, 3>& cell_bohr() const { return cell_; }

    /// @brief GPW MP2 correlation on the converged orbitals of the last
    ///        `calc_energy()` — RKS Γ/multi-k or UKS Γ/multi-k (UMP2).
    ///
    /// **Γ RKS** (`n_kpts == 0`, closed-shell): product RI-GPW (`ri`,
    /// periodic) or one Poisson solve per pair (`ri = false` / isolated).
    ///
    /// **Γ UKS**: unrestricted MP2 (same-spin
    /// αα/ββ + opposite-spin αβ; UMP2 convention) on the dual α/β MO sets.
    ///
    /// **Multi-k RKS** (`n_kpts >= 1` with `C_k` populated): momentum-
    /// conserving RI-GPW sum over sampled k (Del Ben 2012); the Coulomb
    /// kernel is \(4\pi/|q+G|^2\) at the momentum of the pair density.
    /// Requires `ri` and all points of a uniform mesh.
    ///
    /// **Multi-k UKS** (`C_k` and `C_k_beta`): same
    /// momentum-conserving RI-GPW path with unrestricted doubles (SS αα/ββ
    /// + OS αβ). Requires `ri` and a periodic cell.
    ///
    /// Runs at the geometry the last `calc_energy()` converged on.
    /// @param max_virt Virtual orbitals to keep, per spin for UMP2; not given, all.
    /// @param ri Assemble \((ia|jb)\) with RI-GPW. Isolated cells always use Poisson.
    /// @param os_scale Finite factor of the opposite-spin part in `e_corr`.
    /// @param ss_scale Finite factor of the same-spin part in `e_corr`.
    /// @return The owned MP2 result in Hartree per cell (valid until the next `mp2()`).
    /// @throws std::logic_error before `build()` or a converged `calc_energy()`.
    /// @throws std::invalid_argument for nonfinite factors, nonpositive caps, smearing or OT,
    ///         when multi-k `C_k` / `C_k_beta` is missing, when multi-k
    ///         and `!ri` or without all points of a uniform mesh, when no virtuals remain, or for a vanishing
    ///         min HOMO–LUMO gap (< 1e-6 Ha).
    const Mp2Result& mp2(std::optional<int> max_virt = {}, bool ri = true, double os_scale = 1.0,
                         double ss_scale = 1.0);

    /// @brief GPW direct RPA (dRPA) correlation on the converged orbitals of
    ///        the last `calc_energy()` — Γ/multi-k RKS, or **Γ/multi-k UKS (URPA)**.
    ///
    /// **Γ RKS** (`n_kpts == 0`): Coulomb-only singlet Casida
    /// (\(\alpha_{\mathrm{hf}}=0\)) from the same \((ia|jb)\) path as
    /// `mp2()` (product RI-GPW when `ri` and periodic; else Poisson
    /// foothold), then Furche
    /// \(E_c=\tfrac12(\sum\Omega_s-\mathrm{Tr}\,A)\).
    ///
    /// **Multi-k RKS** (`n_kpts >= 1` with `C_k` populated): **finite-\(q\)
    /// inter-\(k\)** RI-GPW dRPA — for each transfer \(q\) on the closed MP
    /// mesh, Casida from transitions \(i_k\to a_{k+q}\) with Coulomb at
    /// \(q\), Furche-averaged
    /// \(E_c=\frac1{N_k}\sum_q\tfrac12(\sum_s\Omega_{q,s}-\mathrm{Tr}\,A_q)\).
    /// Requires `ri`, a periodic cell and all points of a uniform mesh.
    ///
    /// **Γ UKS (URPA):** spin-conserving dRPA over α→α ⊕ β→β (Coulomb
    /// kernel, spins explicit — no closed-shell factor 2). Same-spin
    /// tensors via `mo_eri_ovov{,_ri}`; cross-spin via
    /// `mo_eri_ovov_ab{,_ri}`; Furche \(E_c\) from
    /// `internal::direct_rpa_uhf`. When \(C^\alpha\approx C^\beta\) and
    /// \(n_\alpha=n_\beta\), \(E_c\) is that of the closed shell.
    ///
    /// **Multi-k UKS (URPA):** finite-\(q\) inter-\(k\) spin-conserving
    /// dRPA on \(C_k\) / \(C_k^\beta\) (`internal::direct_rpa_uhf_energy_kpoints`).
    /// Requires `ri` and a periodic cell. The energy is that of RKS dRPA
    /// when \(C^\alpha\approx C^\beta\). `RpaResult::n_occ` / `n_virt` are
    /// spin-orbital totals (\(n_\alpha+n_\beta\), …); `omega_ha` length is
    /// the composite OV space \(n_{\mathrm{ov}}^\alpha+n_{\mathrm{ov}}^\beta\).
    ///
    /// Total energy is dRPA@KS
    /// (\(E_{\mathrm{SCF}}+E_c\); no EXX replacement).
    /// Requires a converged canonical reference with fixed occupations.
    /// @param max_virt Virtual orbitals to keep per spin; not given, all.
    /// @param ri Assemble \((ia|jb)\) with RI-GPW. Isolated cells always use Poisson.
    /// @return The owned RPA result (valid until the next `direct_rpa()`).
    /// @throws std::logic_error before `build()` or a converged `calc_energy()`,
    ///         or when UKS β orbitals are missing.
    /// @throws std::invalid_argument for smearing or OT, when multi-k `C_k` /
    ///         `C_k_beta` is missing, when multi-k and `!ri` or without all
    ///         points of a uniform mesh, when no virtuals remain, or for a
    ///         vanishing HOMO–LUMO gap (< 1e-6 Ha).
    /// @throws std::runtime_error when the dRPA reduction is ill-conditioned.
    const RpaResult& direct_rpa(std::optional<int> max_virt = {}, bool ri = true);

    /// @brief Spectral G0W0 quasiparticle energies on the converged KS
    ///        orbitals of the last `calc_energy()` — Γ/multi-k RKS, or **Γ/multi-k
    ///        UKS (UGW)**.
    ///
    /// **RKS:** dRPA screening reuses the same dielectric path as multi-k
    /// `direct_rpa` / `mp2` (product RI-GPW when `ri` and periodic;
    /// multi-k requires `ri`). Correlation self-energy is the
    /// spectral sum over finite-\(q\) RPA poles. Exact-exchange diagonals
    /// sum the occupied orbitals of all k points with the Coulomb interaction
    /// cut off at the boundary of the crystal of the mesh by default. Local
    /// \(v_{\mathrm{xc}}\) matches the SCF.
    ///
    /// **UKS (Γ and multi-k):** spin-conserving dRPA over α→α ⊕ β→β
    /// (Coulomb kernel, spins explicit), same-spin spectral
    /// \(\Sigma_c^\sigma\), per-spin \(\Sigma_x\), spin-resolved
    /// \(v_{\mathrm{xc}}^\sigma\). Multi-k uses finite-\(q\) inter-\(k\)
    /// \(W\) on `C_k` / `C_k_beta` (requires `ri`). Primary
    /// report is the **α-channel** spectrum / min-direct gap (that of
    /// RKS G0W0 when \(n_\alpha=n_\beta\) and orbitals match).
    ///
    /// QP levels cover every MO of the reported spectrum.
    /// Runs at the geometry the last `calc_energy()` converged on.
    /// @param max_virt Virtual orbitals of the screening per spin; not given, all.
    /// @param ri Assemble \((ia|jb)\) with RI-GPW. Isolated cells always use Poisson.
    /// @param exchange Crystal truncation or periodic exchange without the zero mode.
    /// @throws std::invalid_argument for smeared occupations or periodic exchange in an isolated cell.
    /// @return The owned G0W0 result (valid until the next `g0w0()`).
    /// @throws std::logic_error before `build()` or a converged `calc_energy()`,
    ///         or when UKS β orbitals are missing.
    /// @throws std::invalid_argument with OT, when multi-k `C_k` /
    ///         `C_k_beta` is missing, when multi-k and `!ri` or without all
    ///         points of a uniform mesh along the axes of the cell, when no
    ///         virtuals remain, or for a vanishing HOMO–LUMO gap (< 1e-6 Ha).
    /// @throws std::runtime_error when the dRPA reduction is ill-conditioned.
    const G0W0Result& g0w0(std::optional<int> max_virt = {}, bool ri = true,
                           G0W0Exchange exchange = G0W0Exchange::crystal);

  private:
    friend struct internal::GpwDftAccess;
    friend class GapwRks;

    /// @brief Unbuilt method with the parameters of another.
    GpwDft(const GpwParameters& parameters, const std::array<double, 3>& cell);

    /// @brief Whether the last result converged with the current parameters.
    [[nodiscard]] bool has_reference_() const
    {
        return treatment_ == DensityTreatment::GPW && result_.converged && solved_revision_ == revision();
    }

    /// @brief Reject a fractional reference for methods that partition occupied and virtual orbitals.
    void require_fixed_occupations_(const std::string& caller) const;

    /// @brief Refuse a correlation method without a converged reference.
    /// @param caller Name for the message.
    void check_correlation_(const std::string& caller, std::optional<int> max_virt, bool ri) const;

    /// @brief Atom-level validation behind `build(frame)` (cell already set).
    void build_atoms_(const std::vector<internal::GpwAtom>& reference);

    /// @brief Atom-level SCF behind `calc_energy(frame)`.
    ///
    /// @param source_frame Original coordinates in Å for D2, null for atom-only probes.
    /// @param atoms Atom set at the current geometry [Bohr].
    /// @param guess_C Optional warm-start MO coefficients from an earlier run.
    /// @param guess_P Optional initial-density override (n_ao × n_ao) —
    ///        XL-BOMD auxiliary density or SGCP ASPC prediction. RKS: total
    ///        closed-shell \(P\). UKS: \(P_\alpha\) (requires non-null
    ///        `guess_P_beta`). DIIS replaces the C0-derived \(P\); OT purifies
    ///        it to natural orbitals seeding the manifold. Γ path only.
    /// @param guess_P_beta Optional UKS \(P_\beta\) (null for RKS; both spin
    ///        guesses are required together).
    /// @param guess_P_k Optional multi-k initial densities (size == `n_kpts`;
    ///        RKS total / UKS α). Real `guess_P` with a k mesh throws.
    /// @param guess_P_k_beta Optional multi-k UKS β densities.
    /// @return The owned result of this run.
    /// @throws std::logic_error when called before `build()`.
    /// @throws std::invalid_argument for partial / wrong-spin / wrong-path
    ///         guesses or shape / count mismatch.
    GpwResult& run_atoms_(const Frame* source_frame, std::vector<internal::GpwAtom> atoms,
                          const linalg::RealMatrix* guess_C = nullptr, const linalg::RealMatrix* guess_P = nullptr,
                          const linalg::RealMatrix* guess_P_beta = nullptr,
                          const std::vector<linalg::CplxMatrix>* guess_P_k = nullptr,
                          const std::vector<linalg::CplxMatrix>* guess_P_k_beta = nullptr);

    /// @brief Γ overlap \(S\) at `atoms` — basis assembly only; bit-identical
    ///        to the `GpwResult::S` of a fixed-density run at that geometry.
    /// @throws std::invalid_argument on the k-point path.
    linalg::RealMatrix overlap_atoms_(const std::vector<internal::GpwAtom>& atoms) const;

    /// @brief Multi-k Bloch overlaps \(S_k\) at `atoms` (k-point twin of
    ///        `overlap_atoms_`).
    /// @throws std::invalid_argument on the Γ path.
    std::vector<linalg::CplxMatrix> overlap_k_atoms_(const std::vector<internal::GpwAtom>& atoms) const;

    /// @brief Refuse guesses of the wrong path or with one spin missing.
    void check_guesses_(const internal::GammaGuess& gamma, const internal::BlochGuess& bloch) const;

    /// @brief Terms of the ions, then the solver of the path.
    GpwResult run_impl_(const internal::GpwGeometry& geometry, internal::GpwWorkspace& workspace,
                        const internal::GammaGuess& gamma, const internal::BlochGuess& bloch);

    /// @brief Wire path-local stage Ops + compile Plan (rebinds after move).
    /// @param ks   `gpw::Phase::ks_build` body: publishes energy and residual.
    /// @param mix  `gpw::Phase::mix` body. This and the next two are skipped
    ///             once `GpwConverged` accepts the published values.
    /// @param diag `gpw::Phase::diagonalize` body.
    /// @param dens `gpw::Phase::density` body.
    void ensure_path_stages_(KsBuildStage::Op ks, MixStage::Op mix, DiagonalizeStage::Op diag, DensityStage::Op dens,
                             bool respect_nostop = true);

    /// @brief Path-local Op factory: receives the published energy, residual
    /// and previous energy [Ha], returns stage Ops.
    using PathOpFactory =
        std::function<std::tuple<KsBuildStage::Op, MixStage::Op, DiagonalizeStage::Op, DensityStage::Op>(
            double& e_total, double& err_norm, const double& prev_energy)>;

    /// @brief Run mixing iterations.
    /// @param factory Builds path Ops that write energy and residual.
    /// @param res Receives the iteration count, energy and convergence.
    /// @param respect_nostop Honour the optional GPW debug override.
    /// @return Whether the criteria converged.
    bool drive_path_diis_(const PathOpFactory& factory, ATV::electronic::EnergyResult& res, bool respect_nostop = true);

    /// @brief One OT measurement and orbital-update operation per Driver step.
    /// Measurement returns the physical residual and its limit this step.
    /// Update returns true to give up at its own step limit, never for success.
    using OtMeasure = std::function<OtResidual(int)>;
    using OtUpdate = std::function<bool(int)>;
    bool drive_path_ot_(OtMeasure measure, OtUpdate update, GpwResult& res);

    /// @brief Run the wired stages and drop them, also after an error.
    bool run_stages_(ATV::electronic::EnergyResult& res);

    /// @brief Drop wired stages / Plan / criteria so the next ensure rebinds.
    void reset_built_driver_();

    /// @brief Iteration limit of this solve: `max_iter()`, or the smaller
    ///        budget of a nested one.
    [[nodiscard]] int step_limit_() const;

    /// @brief Run the stages on the parent Runtime, or on an own one.
    /// @return Whether the criteria converged.
    bool drive_stage_loop_(ATV::electronic::EnergyResult& res);

    /// @brief Step and ask the criteria, up to the limit.
    void iterate_(cpu::Runtime& runtime, const std::function<void(int)>& step, ATV::electronic::EnergyResult& res);

    /// @brief Stages fixed by ensure; nothing user-suppliable.
    void validate_components() const override {}

    template <class Input>
    GpwResult& calc_gapw_(Input& frame);

    DensityTreatment treatment_ = DensityTreatment::GPW;
    std::optional<GapwAugmentation> gapw_;
    std::array<double, 3> cell_{}; ///< Orthorhombic cell [Bohr] (from Frame box).
    std::unique_ptr<const internal::GpwGeometry> geometry_;
    internal::GpwWorkspace workspace_;
    GpwResult result_;                  ///< Owned result buffer (last run).
    Mp2Result mp2_result_;              ///< Owned MP2 result buffer (last mp2()).
    RpaResult rpa_result_;              ///< Owned RPA result buffer (last direct_rpa()).
    G0W0Result g0w0_result_;            ///< Owned G0W0 result buffer (last g0w0()).
    unsigned long solved_revision_ = 0; ///< `revision()` the last run solved.
    bool built_ = false;                ///< Whether build() validated the configuration.
    bool solving_ = false;              ///< Reject reentry from user lifecycle callbacks.
    /// Parent Runtime while nested (`build_on`); null for standalone entries.
    cpu::Runtime* host_runtime_ = nullptr;
    /// True during a nested solve: `drive_stage_loop_` steps on the host.
    bool nested_active_ = false;
    int nested_budget_ = -1; ///< Call-scoped cap below `max_iter()`.

    // ── Published loop values ──
    double loop_e_total_ = 0;
    double loop_err_norm_ = 0;
    double loop_prev_energy_ = std::numeric_limits<double>::quiet_NaN();
    double loop_tol_ = 0;          ///< Energy change threshold [Ha].
    double loop_residual_tol_ = 0; ///< Residual threshold of this step [Ha].
    bool loop_skip_update_ = false;
    int loop_iteration_ = 0;
    bool loop_ot_path_ = false; ///< OT updates can carry a newer trial energy.
    bool driver_built_ = false;
    const void* wired_self_ = nullptr;

    std::unique_ptr<KsBuildStage> ks_build_stage_;
    std::unique_ptr<MixStage> mix_stage_;
    std::unique_ptr<DiagonalizeStage> diag_stage_;
    std::unique_ptr<DensityStage> density_stage_;
    std::unique_ptr<GpwConverged> converged_stage_;
};

/// @brief Multi-SCF strain-FD cell stress σ [eV/Å³] (reference for
///        `GpwDft::calc_stress`).
///
/// Fully re-converges the SCF at each strained cell (±h per diagonal axis).
/// Same sign convention and orthorhombic scope as `GpwDft::calc_stress`. Use only
/// as an independent reference in tests; it is slow.
///
/// @param frame Geometry (positions [Å], Z, orthorhombic box [Å]); unchanged.
/// @param method Configured method (parameters + kinds; need not be built).
/// @param h Dimensionless strain step (default 2e-3).
/// @param axes Per-axis mask (x,y,z); masked axes report exactly 0.
/// @return Voigt stress [eV/Å³].
std::array<double, 6> gpw_stress_fd(const Frame& frame, const GpwDft& method, double h = 2e-3,
                                    const std::array<bool, 3>& axes = {true, true, true});

} // namespace ATV::cpu::gpw
