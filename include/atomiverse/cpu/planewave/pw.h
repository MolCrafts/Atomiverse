/// @file cpu/planewave/pw.h
/// @brief cpu::pw::PW — concrete plane-wave DFT method (CPU Driver node).
///
/// Pseudopotential, cutoff, k-mesh, functional and the dispersion term are
/// constructor arguments;
/// SCF knobs are public members (RHF pattern). Frame is the only I/O.
/// Self-consistency is a **Driver loop**: `PW` derives
/// `cpu::Driver<ATV::pw::Phase>`. All product SCF paths (restricted
/// fixed-occupation, collinear fixed-occupation, restricted metallic
/// smearing, collinear + metallic smearing) are owned as stages
/// (`veff → diagonalize → density → mix → check`) with path-local StepFns.
/// Workflow entry: mount it with `outer.on(phase).add(pw)` or call
/// `build`/`calc_energy` directly.
///
/// @code
///   cpu::pw::PW pw{{std::make_shared<cpu::pw::GthPseudopotential>(
///                      molrs::Element::Si, "GTH-PBE-q4")},
///                  /*ecut_ry=*/30.0, /*k_mesh=*/4};
///   pw.build(frame);
///   const auto& result = pw.calc_energy(frame); // [Ry]/Ha on result
/// @endcode
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/internal/derivatives.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/stages/density_stage.h"
#include "atomiverse/cpu/planewave/stages/diagonalize_stage.h"
#include "atomiverse/cpu/planewave/stages/mix_stage.h"
#include "atomiverse/cpu/planewave/stages/pw_converged.h"
#include "atomiverse/cpu/planewave/stages/veff_stage.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/smearing.h"

namespace ATV {
namespace cpu {
namespace pw {

class PW;
namespace internal {
std::array<double, 6> pw_stress_fd_impl(const Frame&, const PW&, double);
struct StressProbe;
struct FinalBandState;
struct PWSetup;
struct PWWorkspace;
struct FinalStateCache;
struct DispersionTerm;
struct GroundState;
GroundState solve_ground_state(const Frame&, const PW&);
class PoissonSolver;
class XCBuilder;
class VeffBuilder;
class DavidsonSolver;
class DensityBuilder;
} // namespace internal

/// @brief Result of a plane-wave DFT total energy calculation.
struct PWResult {
    double energy = 0;      ///< Total energy [Ry], dispersion included.
    double energy_ha = 0;   ///< Total energy [Hartree].
    bool converged = false; ///< Whether SCF converged within max_iter.
    int iterations = 0;     ///< Actual SCF iterations taken.
    /// @brief Collinear magnetization N↑ − N↓ [electrons] after SCF.
    ///        Zero when `spin_polarized == false`. Fixed occupations set this
    ///        exactly to `multiplicity - 1`. With metallic smearing it is the
    ///        self-consistent \(\sum w(f_\uparrow - f_\downarrow)\).
    double magnetization = 0;
    double e_fermi = 0;    ///< Fermi level [Ry] (0 if fixed occupations).
    double n_elec_occ = 0; ///< \(\sum w f\) after last iteration.
    double n_dn = 0; ///< Spin-down electrons (half the count if restricted).
    std::vector<double>
        scf_occupations; ///< Last smeared collinear SCF, spin/k/band order, unweighted. Empty otherwise.
    /// @brief Certified smeared collinear levels [Ha] in spin/k/band order.
    /// Empty until derivative band extraction, or for other fillings.
    std::vector<double> final_eigenvalues_ha;
    /// @brief Unweighted signed occupations aligned with final_eigenvalues_ha.
    std::vector<double> final_occupations;
    double e_entropy = 0; ///< \(-TS\) contribution included in energy [Ry].
    /// @brief Total Monkhorst–Pack k-points of this run (`k_mesh`³ set).
    int n_kpts = 0;
    /// @brief k-points owned by THIS rank under the round-robin MPI
    ///        distribution. Serial (or MPI inactive): equals `n_kpts`.
    int n_kpts_local = 0;
    /// @brief TS energy [Ha] included in the total, zero without TS.
    double ts_energy_ha = 0;
    /// @brief Effective Hirshfeld volumes [Bohr³] in Frame order, empty without TS.
    std::vector<double> ts_volumes;
    /// @brief Effective/free volume ratios in Frame order, empty without TS.
    std::vector<double> ts_ratios;
};

/// @brief Concrete plane-wave DFT method — `cpu::Driver<pw::Phase>` loop node.
///
/// Construction → set members → `build(reference)` → `calc_energy(frame)`.
/// `last_result()` is valid after each `calc_energy()`. Geometry-dependent
/// structures rebuild inside each `calc_energy()` (AIMD / optimize safe).
/// All product SCF paths are driven by the same Driver stages with
/// path-local StepFn bodies (restricted / collinear × fixed / smear).
class PW : public cpu::Driver<ATV::pw::Phase> {
  public:
    bool uses_electronic_frame() const override { return true; }

    bool requires_full_frame() const override { return true; }
    /// Un-hide `cpu::Driver::build()` (Plan compile) alongside `build(frame)`.
    using cpu::Driver<ATV::pw::Phase>::build;

    // ── Identity (constructor arguments, fixed after construction) ────
    /// @brief Immutable shared NC physics; execution state belongs to this PW.
    const std::vector<
        std::shared_ptr<const ::ATV::electronic::NormConservingPotential>>
        potentials;
    /// @brief Wavefunction cutoff [Ry].
    const double ecut_ry;
    /// @brief Resolved charge-density cutoff [Ry].
    const double ecutrho_ry;
    /// @brief Monkhorst-Pack mesh size per dimension (dimensionless).
    const int k_mesh;
    /// @brief Exchange–correlation functional. `XCType::PBE` uses spectral
    ///        density gradients (true GGA) for restricted and collinear spin
    ///        paths; local choices include `XCType::LSDA` (VWN5) and `XCType::PZ81`.
    const cpu::xc::XCType xc;
    /// @brief Optional dispersion. D2 and D3 depend on geometry alone.
    /// TS contributes to the SCF potential. D3 and TS require PBE.
    const ATV::pw::Dispersion dispersion;
    /// @brief Use the rounded PW92 coefficients in PBE correlation. Gaussian
    /// spin smearing then uses the signed spin endpoint.
    const bool rounded_pw92;

    // ── Knobs ──────────────────────────────────────────────────────────
    /// @brief Even FFT dimensions (x, y, z) for density and XC in grid points,
    ///        at least the automatic base extents. Zeros select automatic
    ///        sizing with additional XC padding.
    std::array<int, 3> fft_grid{};
    /// @brief SCF tolerance on the density-change L2 norm (dimensionless).
    ///        The Davidson residual target is bounded by
    ///        `internal::band_residual_target(tol)` = 0.1·tol [Ha]; the
    ///        restricted fixed-occupation SCF uses up to three guard digits.
    double tol = 1e-6;
    /// @brief Maximum SCF iterations (dimensionless).
    int max_iter = 50;
    /// @brief Pulay mixing fraction (dimensionless); collinear spin channels
    ///        share one joint density/residual history.
    double mix_beta = 0.7;
    /// @brief Pulay history window for restricted or joint spin densities
    ///        (dimensionless), also used independently for each DFPT response.
    int pulay_depth = 5;
    /// @brief Collinear spin-polarized KS (nspin=2). Default false = restricted.
    ///        Compatible with metallic `smearing` (shared μ, self-consistent mag).
    ///        With `xc = PBE` uses true collinear spin-GGA (spectral ∇ρ_σ).
    bool spin_polarized = false;
    /// @brief Spin multiplicity 2S+1 (used only when `spin_polarized`).
    ///        Fixed occupations: N↑−N↓ = multiplicity−1. With metallic smearing
    ///        this only seeds the initial ρ↑/ρ↓ split (mag is free in SCF).
    int multiplicity = 1;
    /// @brief Metallic smearing kind (default: fixed occupations).
    ///        May be combined with `spin_polarized` (collinear metals).
    ATV::electronic::Smearing smearing = ATV::electronic::Smearing::none;
    /// @brief Smearing width [Ry]. Required > 0 when smearing is on.
    double degauss = 0.02;
    /// @brief Methfessel–Paxton order \(N\) (used when `smearing == methfessel_paxton`).
    int mp_order = 1;
    /// @brief Extra bands beyond ceil(n_e/2) when smearing is on (per spin if collinear).
    int extra_bands = 4;

    /// @brief Plane-wave DFT using immutable norm-conserving potentials.
    /// @param potentials Ordered providers indexed by atoms.pw_species or unique Z.
    /// @param ecut_ry Wavefunction cutoff [Ry].
    /// @param k_mesh Monkhorst-Pack mesh per dimension (dimensionless).
    /// @param xc Exchange-correlation functional.
    /// @param dispersion Dispersion term; default none.
    /// @param ecutrho_ry Charge cutoff [Ry], default and minimum 4 * ecut_ry.
    /// @param rounded_pw92 Select the rounded PW92 coefficients for PBE-family
    /// functionals.
    /// @throws std::invalid_argument for an incompatible PW92 selection, a null potential, for D3 with a
    ///         functional other than PBE, or for invalid D2 parameters.
    PW(std::vector<
           std::shared_ptr<const ::ATV::electronic::NormConservingPotential>>
           potentials,
       double ecut_ry, int k_mesh, cpu::xc::XCType xc = cpu::xc::XCType::PBE,
       ATV::pw::Dispersion dispersion = {}, bool rounded_pw92 = false,
       std::optional<double> ecutrho_ry = {});

    ~PW();
    PW(PW&&);
    PW& operator=(PW&&) = delete;
    PW(const PW&) = delete;
    PW& operator=(const PW&) = delete;

    /// @brief Allocate step helpers and validate Frame species against the
    ///        providers. `calc_energy()` calls it lazily and validates every geometry.
    /// @param reference Frame used to validate every atom's identity.
    /// @throws std::invalid_argument for invalid slots, missing providers or duplicate Z without atoms.pw_species.
    void build(const cpu::Frame& reference);

    /// @brief Plane-wave SCF at the frame's current geometry.
    ///
    /// Lazily calls `build(frame)` when it has not run yet. Exhausting
    /// `max_iter` is **not** an error: the returned result carries
    /// `converged == false` and the last density's energy, so callers must
    /// read the flag.
    ///
    /// @param frame Atom positions [Å], types (Z), and simulation cell.
    /// @return Owned `PWResult` (valid until next `calc_energy()`).
    /// @throws std::invalid_argument when the restricted, fixed-occupation
    ///         path is handed an odd valence-electron count
    ///         (`internal::require_closed_shell`, the same gate
    ///         `calc_forces()` and `calc_stress()` apply — an energy the
    ///         gradient paths refuse is not one this path may report); when
    ///         `spin_polarized` is set with `multiplicity < 1` or with a
    ///         multiplicity whose parity contradicts the electron count; and
    ///         from `build()` when the pseudopotential source is missing,
    ///         doubly set, or unresolvable.
    PWResult& calc_energy(const cpu::Frame& frame);

    /// @brief `calc_energy(const Frame&)`, then writes the total (or Mermin free)
    ///        energy [eV] to `frame.meta[kEnergy]`.
    /// @param frame Atom positions [Å], types (Z), and simulation cell.
    /// @return Owned `PWResult` (valid until the next `calc_energy()` / `calc_forces()` /
    ///         `calc_stress()`).
    /// @throws as `calc_energy(const Frame&)`.
    PWResult& calc_energy(Frame& frame);

    /// @brief SCF + analytic ionic forces (local Hellmann–Feynman + Ewald +
    ///        Kleinman–Bylander nonlocal) at the Frame's geometry.
    ///
    /// Writes `kAtom_fx/fy/fz` [eV/Å] (overwritten, not accumulated) and
    /// `frame.meta[kEnergy]` [eV] — the energy of the same SCF the forces are
    /// the gradient of.
    /// @param frame Atom positions [Å], types (Z), and simulation cell.
    /// @return Owned `PWResult` of that SCF (also `last_result()`).
    /// @throws std::runtime_error when the SCF does not converge within
    ///         `max_iter`; the frame is left unchanged.
    /// @throws std::invalid_argument on an empty frame; on `degauss <= 0`
    ///         with smearing on; on a `multiplicity` incompatible with the
    ///         electron count; and, on the restricted fixed-occupation path,
    ///         on an odd valence-electron count.
    PWResult& calc_forces(Frame& frame);

    /// @brief Cell stress after one reference SCF at the Frame's geometry.
    ///
    /// BLYP uses the analytic tensor for Fermi-Dirac RKS and UKS only.
    /// Admitted LSDA/PBE-family RKS/UKS fixed, FD, Gaussian or MP1 ensembles use
    /// a closed-form six-component orbital-functional virial and one unstrained
    /// final-band sweep, shared with forces in a combined request. MP1 retains
    /// signed occupations without adding a separate entropy pressure.
    /// A nominally empty minority is admitted for fixed, FD, Gaussian and
    /// LSDA MP1. Smeared spins share one chemical potential. Only exactly
    /// zero minority occupations suppress the minority orbital density.
    /// Reference SCF metadata is preserved. General k meshes use one
    /// distributed sweep. Fixed band-index filling imposes explicit occupations
    /// per k point; it does not assert a global insulating gap.
    /// Other domains use the numerical path below.
    ///
    /// One SCF + Hellmann–Feynman cell derivatives (kinetic, Hartree, local
    /// PP, Ewald, XC, KB nonlocal) as central differences of the
    /// non-self-consistent energy under symmetric strain at the converged
    /// density. Reference integer modes and FFT shapes remain fixed; their
    /// metric, kinetic energies and ionic operators follow the strain.
    /// Matches strain-FD of the total energy for fixed occupations,
    /// or of the smearing free energy (Mermin for FD) under restricted or collinear metallic
    /// `smearing`. Collinear smeared samples use one chemical potential
    /// shared by both spin channels, fractional occupations and entropy.
    /// Mechanical sign: \(\sigma=-(1/\Omega)\partial E/\partial
    /// \varepsilon\). Writes the extensive virial \(W=\sigma\Omega\) [eV]
    /// to `frame.meta[kStress]` (overwritten) and the energy [eV] to
    /// `kEnergy`. `last_result()` retains the complete reference SCF result.
    /// Off-diagonal Voigt entries are physical tensor components, with the
    /// factor of two from symmetric shear included in the normalization.
    /// @param frame Atom positions [Å], types (Z), and simulation cell.
    /// @return Voigt stress \((\sigma_{xx},\sigma_{yy},\sigma_{zz},
    ///         \sigma_{xy},\sigma_{xz},\sigma_{yz})\) [eV/Å³].
    /// @throws std::runtime_error when the SCF does not converge within
    ///         `max_iter`.
    /// @throws std::invalid_argument on an empty frame or non-positive cell
    ///         volume; on
    ///         `degauss <= 0` with smearing on; on an incompatible
    ///         `multiplicity`; and on an odd valence count on the restricted
    ///         fixed-occupation path.
    std::array<double, 6> calc_stress(Frame& frame);

    /// @brief Display name in plan dumps and binding diagnostics.
    /// @return `"pw"`.
    std::string name() const { return "pw"; }
    /// @brief Energy source for an outer loop's validation.
    /// @return true.
    bool provides_energy() const override { return true; }
    /// @brief Force source for an outer loop's validation.
    /// @return true.
    bool provides_force() const override { return true; }

    /// @brief Nested mount: remember the parent Runtime the SCF runs on.
    /// @param rt Parent Runtime.
    void build_on(cpu::Runtime& rt) override;
    /// @brief One nested solve at the frame's geometry: the SCF stage plan
    ///        runs on the parent Runtime, then energy [eV], forces [eV/Å]
    ///        (when the phase requests them) and the virial σΩ [eV] (when it
    ///        requests stress) are accumulated onto the frame — one SCF
    ///        serves all three.
    /// @param ctx Parent Context (requests read from `ctx.exec`).
    /// @param frame Parent Frame.
    /// @param budget Ignored; the SCF runs to convergence or `max_iter`.
    /// @return SCF iterations.
    /// @throws std::runtime_error when the SCF does not converge within
    ///         `max_iter`; nothing is added to the frame.
    int run_nested_erased(cpu::Context& ctx, cpu::Frame& frame,
                          int budget) override;
    /// @brief Detach from the parent Runtime.
    /// @param rt Parent Runtime.
    void destroy_on(cpu::Runtime& rt) override;

    /// @brief Most recent SCF result.
    const PWResult& last_result() const { return result_; }

  private:
    friend class internal::Derivatives;
    friend struct internal::StressProbe;
    friend internal::GroundState internal::solve_ground_state(const Frame&,
                                                              const PW&);
    friend std::array<double, 6> internal::pw_stress_fd_impl(const Frame&,
                                                             const PW&, double);
    PWResult& run_native_(const Frame& frame, const PW* spin_reference);
    void evaluate_(const Frame& frame,
                   std::vector<std::array<double, 3>>* forces,
                   std::array<double, 6>* stress,
                   internal::FinalBandState* analytic_state = nullptr);
    /// @brief Electronic forces [eV/Å] and stress [eV/Å³] of the SCF that
    ///        `evaluate_` ran or reused (no dispersion).
    void electronic_derivatives_(const Frame& frame,
                                 std::vector<std::array<double, 3>>* forces,
                                 std::array<double, 6>* stress,
                                 internal::FinalBandState* analytic_state);
    /// @brief Dispersion term of the last `calc_energy()` geometry; null without one.
    std::unique_ptr<internal::DispersionTerm> dispersion_term_;
    std::unique_ptr<const internal::PWSetup> setup_;
    std::unique_ptr<internal::PWWorkspace> workspace_;
    /// @brief Final state of the last derivative request; a following
    ///        request with an equal `internal::SolveKey` reuses it instead
    ///        of another SCF. Every `calc_energy()` drops it.
    std::unique_ptr<internal::FinalStateCache> final_state_;
    /// @brief Wire path-local stage StepFns + compile Plan (rebuilds each drive).
    /// The tolerances [Bohr⁻³, Ha] go to `PwConverged`.
    void ensure_driver_built_(VeffStage::StepFn veff,
                              DiagonalizeStage::StepFn diag,
                              DensityStage::StepFn dens, MixStage::StepFn mix,
                              AccReal density_tolerance,
                              AccReal band_tolerance);

    /// @brief Drop wired stages / Plan / criteria so the next ensure rebinds.
    void reset_built_driver_();

    /// @brief Stages fixed by ensure; nothing user-suppliable.
    void validate_components() const override {}

    /// @brief Shared Driver loop: setup_pass → step_once × N → poll_criteria.
    /// @param max_iter_in SCF iteration budget (dimensionless).
    /// @param res Result buffer (writes iterations / converged).
    /// @param reference Geometry of a standalone loop.
    void drive_stage_loop_(int max_iter_in, PWResult& res,
                           const cpu::Frame& reference);

    bool built_ = false;
    std::unique_ptr<internal::PoissonSolver> poisson_;
    std::unique_ptr<internal::XCBuilder> xc_;
    std::unique_ptr<internal::VeffBuilder> veff_;
    std::unique_ptr<internal::DensityBuilder> density_;
    std::unique_ptr<internal::DavidsonSolver> davidson_;
    int davidson_bands_ = 0;
    PWResult result_;

    /// Published by the diagonalization stage, judged by PwConverged.
    PwSweep sweep_;
    bool driver_built_ = false;
    const void* wired_self_ = nullptr;
    /// Parent Runtime while nested (`build_on`); null for standalone entries.
    cpu::Runtime* host_runtime_ = nullptr;
    /// True during a nested solve: `drive_stage_loop_` steps on the host.
    bool nested_active_ = false;

    std::unique_ptr<VeffStage> veff_stage_;
    std::unique_ptr<DiagonalizeStage> diag_stage_;
    std::unique_ptr<DensityStage> density_stage_;
    std::unique_ptr<MixStage> mix_stage_;
    std::unique_ptr<PwConverged> converged_stage_;
};

/// @brief Finite-difference ionic forces [eV/Å] (oracle for analytic).
///
/// Central differences of the SCF total energy in each Cartesian coordinate:
/// \(F_{i\alpha} = -[E(R_{i\alpha}+h) - E(R_{i\alpha}-h)] / 2h\), with \(E\)
/// converted from the solver's Ry to eV by `rounded_units::rydberg_to_ev` so the
/// result is in the engine's eV/Å. That is \(6N\) full SCF solves for \(N\)
/// atoms, so this is the correctness oracle for `PW::calc_forces`, never
/// the production path.
///
/// @param frame  Geometry [Å]; not mutated (each solve runs on a displaced
///               copy).
/// @param method Plane-wave method members; copied per displacement via
///               `internal::copy_pw_params`.
/// @param h_ang  Displacement step [Å], default 1e-3. Must be > 0: too small
///               and the SCF tolerance dominates, too large and the cubic
///               truncation error does.
/// @return Per-atom force triples \((F_x, F_y, F_z)\) [eV/Å], one per atom
///         in Frame order.
/// @throws std::runtime_error when a displaced SCF does not converge.
/// @throws std::invalid_argument when @p h_ang <= 0 or the frame has no
///         atoms, plus anything the \(6N\) `PW::calc_energy` calls themselves throw.
std::vector<std::array<double, 3>>
pw_forces_fd(const cpu::Frame& frame, const PW& method, double h_ang = 1e-3);

/// @brief Strain finite-difference cell stress oracle [eV/Å³] (Voigt).
///
/// Central differences of SCF energy under symmetric strain at fixed
/// fractional coordinates. For spin PBE-family MP1, one central SCF seeds
/// the twelve independent strained SCFs to follow the same magnetic state.
/// Other settings require only the twelve strained SCFs. Dual-gate oracle for
/// `PW::calc_stress` when the cutoff mode sets remain unchanged. This helper
/// re-enumerates the hard cutoff at each sample; modes crossing the cutoff
/// can produce discontinuous finite differences. The production NSCF path
/// instead holds the reference integer basis fixed.
///
/// @param frame Geometry [Å]; not mutated.
/// @param method Plane-wave method members.
/// @param h Dimensionless strain step (must be > 0).
/// @return Six compression-positive Voigt components in the frame stress units.
/// @throws std::runtime_error if a strained SCF fails to converge.
std::array<double, 6> pw_stress_fd(const cpu::Frame& frame, const PW& method,
                                   double h = 2e-3);

} // namespace pw
} // namespace cpu
} // namespace ATV
