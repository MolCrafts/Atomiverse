/// @file cpu/scf/mean_field_method.h
/// @brief Shared CRTP (curiously recurring template pattern) base for the
///        concrete Gaussian mean-field methods: `MeanFieldMethod<D>` (base of
///        RHF / ROHF / UHF / RKS / UKS).
///
/// A concrete method takes its identity as constructor arguments (e.g. `RHF{BasisSet::STO3G, charge,
/// tol}`) and its settings through `set_*`. Integrals and AO workspaces are private members; the
/// engines take `internal::IntegralView` (non-owning refs).
///
/// `MeanFieldMethod<D>` derives from `cpu::Driver<ATV::scf::Phase>`, so the SCF is a driver loop, and
/// from the tag `HF`; it is not a Component. Standalone entry is `calc_energy(frame)`; under the force
/// or energy phase of an outer MD/Evaluate/Minimize it runs via `run_nested` → `drive_scf_`. Methods
/// that start from a converged reference (`post_hf.h`, `cisd.h`, `g0w0.h`, `adc.h`, `rpa.h`, `bse.h`,
/// `gf2.h`, `tdhf.h`, `solvent.h`, `nuclear_hessian.h`, `response.h`) are separate types.
///
/// @code
/// cpu::scf::RHF rhf{BasisSet::STO3G};
/// // or: RHF{BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-10, /*max_iter=*/100};
///   rhf.calc_energy(frame);                              // eV on frame.meta[kEnergy]
///   GradientResult g = rhf.calc_forces(frame);     // or bind rhf at a force phase
/// @endcode
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/electronic/cpmd.h"
#include "atomiverse/cpu/electronic/electronic_thermostat.h"
#include "atomiverse/cpu/electronic/xl_bomd.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include "atomiverse/cpu/scf/scf_enums.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/scf/stages/density_stage.h"
#include "atomiverse/cpu/scf/stages/diagonalize_stage.h"
#include "atomiverse/cpu/scf/stages/fock_stage.h"
#include "atomiverse/cpu/scf/stages/mix_stage.h"
#include "atomiverse/cpu/scf/stages/rohf_couple_stage.h"
#include "atomiverse/cpu/scf/stages/scf_converged.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/energy_result.h"

namespace ATV::cpu
{
namespace internal
{
struct Mulliken;
}

namespace electronic
{
class ASPCPredictor; // Kolafa density extrapolator (aspc_predictor.h)
template <typename Method>
class CarParrinelloMethod;
template <typename Method>
class XlBomdMethod;
} // namespace electronic

namespace scf
{

namespace internal
{
struct FrozenPolarization;
class Pcm; // continuum solvent private workspace (pcm.h)

// Pack occupied MOs in determinant order for MOM references and spin analysis.
RealMatrix gather_occupied_columns(const SlaterDeterminant& det, SlaterDeterminant::Spin spin);
} // namespace internal

// Post-HF, solvent, and response are friends so they can read the converged
// reference. They are not methods of this class.
template <typename Method>
class MP2;
template <typename Method>
class MP3;
template <typename Method>
class MP4;
template <typename Method>
class FCI;
class DMET;
class SelectedCI;
class ROHF;
class UHF;
template <typename Method>
class CASCI;
template <typename Method>
class CASSCF;
template <typename Method>
class NEVPT2;
template <typename Method>
class CCSD;
template <typename Method>
class CC2;
template <typename Method>
class WithSolvent;
template <typename Method>
class Hessian;
template <typename Method>
class Polarizability;
template <typename Method>
class Stability;
template <typename Method>
class TDA;
template <typename Method>
class TDHF;
template <typename Method>
class TDDFT;
template <typename Method>
class SfTDA;
template <typename Method>
class SfTDHF;
template <typename Method>
class CISD;
template <typename Method>
class G0W0;
template <typename Method>
class ADC;
template <typename Method>
class DirectRPA;
template <typename Method>
class BSE;
template <typename Method>
class GF2;

/// @brief Shared view for observers/recorders after a method run.
///
/// `shells` is the basis-function set (pointer storage owned by the method's
/// private integral workspace via shared_ptr aliasing). Spin treatment is
/// read from the wavefunction (`result->restricted()`). Integral storage is
/// method-private (not a public bag).
struct MeanFieldOutputs
{
    std::shared_ptr<const SlaterDeterminant> result;
    std::shared_ptr<const std::vector<native::Shell>> shells;
    std::shared_ptr<const bool> ready;

    /// @brief Cartesian→spherical transform of the pack (empty tensor for
    ///        Cartesian-convention bases). Consumers that rebuild integrals
    ///        from `shells` (Cartesian) sandwich with this to match the
    ///        determinant's AO dimension.
    std::shared_ptr<const xt::xtensor<double, 2>> c2s;

    /// @brief ECP family resolved for this determinant, including basis defaults.
    ///        Empty or absent for an all-electron basis without a core potential.
    std::shared_ptr<const std::string> ecp{};
};

/// @brief Shared members and Frame API for concrete mean-field methods.
///
/// CRTP: `Derived` = `RHF`/`UHF`/`RKS`/`UKS`/… .
///
/// Derives `cpu::Driver<ATV::scf::Phase>` (the self-consistency loop node)
/// and pure tag `HF` (not a Component). Nested binding is a native driver node;
/// the sole compute entry is `drive_scf_` (via `calc_energy` / `calc_forces` / nested
/// `run_nested_erased`).
///
/// Also a `cpu::TimestepConsumer`, but only as `CarParrinelloMethod`: Car–Parrinello
/// propagates the electrons on the nuclear clock, which the MD integrator owns
/// (`timestep_required()` tracks the flag exactly, so a Born–Oppenheimer run
/// never demands an integrator).
template <typename Derived>
class MeanFieldMethod : public cpu::Driver<ATV::scf::Phase>,
                        public HF,
                        public cpu::TimestepConsumer,
                        public cpu::QmEvaluator,
                        public cpu::EmbeddingEvaluator
{
  public:
    bool timestep_in_femtoseconds() const override { return true; }

    bool uses_electronic_frame() const override { return true; }

    /// @brief Set OpenMP threads for both integral setup and SCF stages.
    /// @param n Positive thread count; zero keeps the runtime default.
    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): forwards to the base after it notes the count
    void set_threads(int n);
    bool requires_full_frame() const override { return true; }
    bool provides_energy() const override { return true; }
    bool provides_force() const override { return compute_force_; }
    cpu::TimestepConsumer* timestep_consumer() override { return this; }
    /// @brief A minimizer may keep this method's accepted line-search trial.
    ///
    /// Line-search trials and committed solves share the plain warm-start
    /// density, so a kept trial is the converged SCF at the accepted geometry
    /// and differs from a replay only through its starting guess (inside the
    /// SCF tolerance). A guess owner that ticks with the nuclear clock — the
    /// ASPC predictor, XL-BOMD or Car–Parrinello — makes trials and commits
    /// differ, so any of them disables reuse.
    bool trial_invariant() const override { return !cpmd_ && !xl_bomd_ && !use_predictor_; }

  private:
    friend Derived;
    template <typename Method>
    friend class ATV::cpu::electronic::CarParrinelloMethod;
    template <typename Method>
    friend class ATV::cpu::electronic::XlBomdMethod;
    friend struct ATV::cpu::internal::Mulliken;
    template <typename Method>
    friend class MP2;
    friend class EDA;
    friend class F12Pairs;
    friend class RKS;
    template <typename Method>
    friend class NPA;
    template <typename Method>
    friend class MP3;
    template <typename Method>
    friend class MP4;
    template <typename Method>
    friend class FCI;
    friend class DMET;
    friend class SelectedCI;
    template <typename Method>
    friend class CASCI;
    template <typename Method>
    friend class CASSCF;
    template <typename Method>
    friend class NEVPT2;
    template <typename Method>
    friend class CCSD;
    template <typename Method>
    friend class CC2;
    template <typename Method>
    friend class WithSolvent;
    template <typename Method>
    friend class Hessian;
    friend class TkatchenkoScheffler;
    template <typename Method>
    friend class Polarizability;
    template <typename Method>
    friend class Stability;
    template <typename Method>
    friend class TDA;
    template <typename Method>
    friend class TDHF;
    friend class RTTDHF;
    template <typename Method>
    friend class TDDFT;
    template <typename Method>
    friend class SfTDA;
    template <typename Method>
    friend class SfTDHF;
    template <typename Method>
    friend class CISD;
    template <typename Method>
    friend class G0W0;
    template <typename Method>
    friend class ADC;
    template <typename Method>
    friend class DirectRPA;
    template <typename Method>
    friend class BSE;
    template <typename Method>
    friend class GF2;

  public:
    // ── Identity (constructor arguments, fixed after construction) ────
    /// @brief Gaussian basis set.
    [[nodiscard]] BasisSet basis() const { return basis_; }
    /// @brief Molecular charge [e] (electrons = ΣZ − charge).
    [[nodiscard]] int charge() const { return charge_; }

    // ── Hamiltonian ───────────────────────────────────────────────────
    /// @brief Make the listed atoms basis-only sites (Boys–Bernardi counterpoise).
    ///
    /// A ghost carries basis functions but neither nuclear charge nor electrons.
    /// The markers live on the method because a Frame has no species Z = 0.
    /// Hartree–Fock only: the radii of the Kohn–Sham grids depend on Z, so
    /// RKS / UKS throw in `calc_energy`.
    /// @param indices Local atom indices, nonnegative; empty removes the ghosts.
    void set_ghost_atoms(std::vector<int> indices);
    /// @brief Local indices of the basis-only atoms.
    [[nodiscard]] const std::vector<int>& ghost_atoms() const { return ghost_atoms_; }

    /// @brief Select an effective-core-potential family.
    ///
    /// Atoms with a row in the table run valence-only (nuclear terms with Z_val,
    /// semi-local U in the core Hamiltonian); the others keep all electrons
    /// (def2 convention: Z ≤ 36).
    /// @param family "def2-ECP" (default for MINIX, Def2MSVP and both Def2TZVPPD variants),
    ///        "def2-ECP+Stuttgart-RSC" (default for Def2mTZVP) or empty for the basis default.
    ///        Required cores cannot be omitted.
    /// @throws std::runtime_error for an unknown family.
    void set_ecp(std::string family);
    /// @brief ECP family set by the caller; empty means the default of the basis set.
    [[nodiscard]] const std::string& ecp() const { return ecp_; }

    /// @brief Spin-free exact-two-component scalar relativity (x2c-1e).
    ///
    /// Replaces the one-electron core Hamiltonian by the one-step h^X2C built from
    /// {S, T, V, ⟨∇|V|∇⟩} in the contracted AO basis (Kutzelnigg–Liu /
    /// Peng–Reiher). S, the ERIs and the Fock loop stay non-relativistic, which is
    /// the definition of x2c-1e. Analytic forces use dh^X2C.
    ///
    /// An atom that carries an ECP throws in `calc_energy`: its parameters already
    /// contain scalar relativity. Car–Parrinello with x2c throws. Expectation
    /// values of property operators (dipole, ESP, multipoles) are not picture-change
    /// transformed.
    /// @param enabled Use h^X2C.
    void set_x2c(bool enabled)
    {
        if (x2c_ != enabled)
            invalidate_open_shell_reference_();
        x2c_ = enabled;
    }
    /// @brief Whether the core Hamiltonian is h^X2C.
    [[nodiscard]] bool x2c() const { return x2c_; }

    /// @brief Embed the molecule in point charges, which are never stored on the Frame.
    /// @param sites Positions [Å] and charges [e], finite; empty is the vacuum.
    /// @param self_energy Count the Coulomb energy and forces between the sites.
    ///        Pass false when a force field already has them.
    void set_point_charges(std::vector<cpu::EmbeddingSite> sites, bool self_energy = true);
    /// @brief Embedding charges.
    [[nodiscard]] const std::vector<cpu::EmbeddingSite>& point_charges() const { return point_charges_; }
    /// @brief Whether the site–site Coulomb energy is counted.
    [[nodiscard]] bool embed_self_energy() const { return embed_self_energy_; }

    /// @brief Uniform external electric field; the origin is the center of nuclear charge.
    ///
    /// Keep |F| ≲ 1e-4 a.u.: in a static field the energy has no lower bound and a
    /// diffuse basis can ionize.
    /// @param field (Ex, Ey, Ez) [a.u.], finite.
    void set_external_field(const std::array<double, 3>& field);
    /// @brief External field [a.u.].
    [[nodiscard]] const std::array<double, 3>& external_field() const { return external_field_; }

    /// @brief Add DFT-D4 dispersion to the energy and the forces. D3(BJ) is the
    ///        separate `scf::D3BJ` potential, mounted beside the method.
    /// @param dispersion Copy of the D4 parameters, or no value to disable D4.
    /// @throws std::invalid_argument if the D4 charge [e] differs from charge().
    void set_dispersion(std::optional<D4> dispersion);
    /// @brief D4 parameters, or no value.
    [[nodiscard]] const std::optional<D4>& dispersion() const { return dispersion_; }

    /// @brief Fraction of exact exchange in place of the one of the functional.
    /// Changing or clearing the override requires a fresh SCF solve before response.
    /// @param fraction Finite and nonnegative; no value restores the functional.
    ///        `calc_energy` throws for a positive fraction with an external functional.
    void set_exact_exchange(std::optional<double> fraction);
    /// @brief Exact-exchange fraction set by the caller.
    [[nodiscard]] std::optional<double> exact_exchange() const { return exact_exchange_; }

    /// @brief Add the VV10 nonlocal correlation to the solve, which makes WB97M the
    ///        complete ωB97M-V functional (b = 6.0, C = 0.01).
    ///
    /// Both spins see the potential of the total density, integrated on the grid of
    /// the functional. RKS and UKS energies only: `calc_energy` throws together with
    /// a solvent, D4, SOSCF, MOM or `set_exact_exchange`, and forces, Hessians,
    /// excited states and use inside a loop throw as well.
    /// @param enabled Include the term.
    /// @throws std::invalid_argument for another method or functional.
    void set_vv10(bool enabled);
    /// @brief Whether the VV10 term is included.
    [[nodiscard]] bool vv10() const { return vv10_; }

    // ── Convergence ───────────────────────────────────────────────────
    /// @brief Set the convergence thresholds.
    /// @param tol Energy change |ΔE| between iterations [Hartree], > 0.
    /// @param residual Positive threshold for the DIIS error Frobenius norm [Hartree]. Defaults to sqrt(tol).
    void set_convergence(double tol, std::optional<double> residual = {});
    /// @brief Energy threshold [Hartree].
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief DIIS-error threshold [Hartree], derived from `tol()` unless it was set.
    [[nodiscard]] double residual_tol() const { return residual_tol_(tol_); }

    /// @brief Cap the SCF iterations.
    /// @param n At least 1.
    void set_max_iter(int n);
    /// @brief Iteration cap.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief DIIS extrapolation of the Fock matrix from the error vectors of the
    ///        previous iterations (Pulay).
    /// @param history Iterates kept, ≥ 0; 0 turns every mixer off.
    /// @param start First iteration (from 0) that is stored; extrapolation needs two.
    void set_diis(int history, int start = 1);
    /// @brief Iterates kept by DIIS; 0 is off.
    [[nodiscard]] int diis_history() const { return diis_history_; }
    /// @brief First iteration that DIIS stores.
    [[nodiscard]] int diis_start() const { return diis_start_; }

    /// @brief Choose the Fock mixer. EDIIS and ADIIS work far from convergence, so
    ///        both hand over to CDIIS for the rest of the run.
    /// @param kind Mixer family.
    /// @param switch_tol max|DIIS error| below which CDIIS takes over, ≥ 0. Not
    ///        used by `MixerKind::CDIIS`.
    void set_mixer(MixerKind kind, double switch_tol = 1e-2);
    /// @brief Fock mixer.
    [[nodiscard]] MixerKind mixer() const { return mixer_; }
    /// @brief max|DIIS error| of the handover to CDIIS.
    [[nodiscard]] double mixer_switch_tol() const { return mixer_switch_tol_; }

    /// @brief Damp the density until DIIS extrapolates.
    /// @param fraction Share of the old density that is kept, in [0, 1).
    void set_damping(double fraction);
    /// @brief Share of the old density that is kept.
    [[nodiscard]] double damping() const { return damping_; }

    /// @brief Shift the virtual orbitals up after mixing. The energy stays physical.
    /// @param shift [Hartree], finite; magnitudes up to 1e-4 are skipped.
    void set_level_shift(double shift);
    /// @brief Virtual level shift [Hartree].
    [[nodiscard]] double level_shift() const { return level_shift_; }

    /// @brief Drop overlap eigenvectors with small eigenvalues.
    /// @param threshold Finite; 0 or less keeps every vector.
    void set_linear_dependency_threshold(double threshold);
    /// @brief Overlap eigenvalue below which a vector is dropped.
    [[nodiscard]] double linear_dependency_threshold() const { return lindep_threshold_; }

    /// @brief Second-order finish (SOSCF): once max|DIIS error| falls below `start`,
    ///        CIAH augmented-Hessian Newton rotations C ← C·exp(κ) replace the
    ///        diagonalization for the rest of the run (Sun, arXiv:1610.08423).
    ///
    /// RHF and UHF only; the other methods throw in `calc_energy`. Iteration 0
    /// always diagonalizes, so that the orbitals belong to the guess density.
    /// @param enabled Use the Newton steps.
    /// @param start max|DIIS error| of the switch; 0 or less switches at iteration 1.
    /// @param max_micro Davidson steps of one augmented-Hessian solve, ≥ 1.
    /// @param trust Bound on the rotation norm ‖κ‖₂, > 0. It halves when a step
    ///        raises the energy.
    void set_soscf(bool enabled, double start = 0.25, int max_micro = 12, double trust = 0.4);
    /// @brief Whether the second-order finish is on.
    [[nodiscard]] bool soscf() const { return soscf_; }
    /// @brief max|DIIS error| at which the Newton steps start.
    [[nodiscard]] double soscf_start() const { return soscf_start_; }
    /// @brief Davidson steps of one augmented-Hessian solve.
    [[nodiscard]] int soscf_max_micro() const { return soscf_max_micro_; }
    /// @brief Bound on the rotation norm.
    [[nodiscard]] double soscf_trust() const { return soscf_trust_; }

    /// @brief Choose the density of a cold start.
    void set_init_guess(InitGuess guess) { init_guess_ = guess; }
    /// @brief Density of a cold start.
    [[nodiscard]] InitGuess init_guess() const { return init_guess_; }

    /// @brief Keep the occupied subspace of a reference determinant (ΔSCF) instead
    ///        of filling the lowest orbitals.
    /// @param style `MomStyle::MOM` or `MomStyle::IMOM`; see `MomStyle`.
    /// @param reference Its occupations select the columns, which are copied.
    /// @throws std::invalid_argument for `MomStyle::Off` or an empty α occupation.
    void set_mom(MomStyle style, const SlaterDeterminant& reference);
    /// @brief Fill the lowest orbitals again.
    void clear_mom();
    /// @brief Occupation rule.
    [[nodiscard]] MomStyle mom() const { return mom_; }

    // ── Fock build ────────────────────────────────────────────────────
    /// @brief Fit the two-electron integrals (RI). RHF / UHF / RKS / UKS energies;
    ///        molecular RHF/UHF analytic forces require RI::JK and include the
    ///        auxiliary basis response. ROHF, GHF and SOSCF reject fitting.
    /// @param mode `RI::None` is the exact integrals, `RI::J` fits the Coulomb
    ///        matrix, `RI::JK` also the exchange.
    /// @param aux_basis Auxiliary basis; an element without a row throws in
    ///        `calc_energy`.
    void set_density_fitting(RI mode, AuxBasis aux_basis = AuxBasis::Def2JKFIT);
    /// @brief Density-fitting mode.
    [[nodiscard]] RI density_fitting() const { return ri_; }
    /// @brief Auxiliary basis of the fit.
    [[nodiscard]] AuxBasis aux_basis() const { return aux_basis_; }

    /// @brief Choose the algorithm of the Coulomb matrix. The exchange stays direct.
    /// @param kind `Coulomb::CFMM` excludes density fitting; `calc_energy` throws.
    /// @param cfmm_order Multipole order of CFMM, ≥ 0. The far-field error falls
    ///        geometrically with it.
    /// @param cfmm_threshold Charge fraction allowed outside the extent of a pair,
    ///        in (0, 1); it sets r_ext = √(2/ζ)·erfc⁻¹(ε) [Bohr].
    void set_coulomb(Coulomb kind, int cfmm_order = 10, double cfmm_threshold = 1e-9);
    /// @brief Algorithm of the Coulomb matrix.
    [[nodiscard]] Coulomb coulomb() const { return coulomb_; }
    /// @brief Multipole order of CFMM.
    [[nodiscard]] int cfmm_order() const { return cfmm_order_; }
    /// @brief Extent threshold of CFMM.
    [[nodiscard]] double cfmm_threshold() const { return cfmm_threshold_; }

    /// @brief Use a named grid for the exchange–correlation integrals and the SAP guess.
    ///        `GridLevel::Fine` unless set.
    void set_grid(GridLevel level);
    /// @brief Use the same unpruned grid on every atom (`GridLevel::SG0`).
    /// @param n_radial Radial shells per atom, ≥ 1.
    /// @param n_angular Lebedev points per shell, as supported by MolecularGrid.
    /// @throws std::invalid_argument for invalid counts, leaving the grid unchanged.
    void set_grid(int n_radial, int n_angular);
    /// @brief Named grid.
    [[nodiscard]] GridLevel grid_level() const { return grid_level_; }
    /// @brief Radial shells per atom of an unpruned grid.
    [[nodiscard]] int n_radial() const { return n_radial_; }
    /// @brief Lebedev points per shell of an unpruned grid.
    [[nodiscard]] int n_angular() const { return n_angular_; }

    /// @brief Process memory budget. Up to 95% of it may hold the integrals; the
    ///        exact J/K engine computes the quartets again when they do not fit.
    /// @param megabytes Finite and ≥ 0; 0 stores nothing.
    void set_max_memory_mb(double megabytes);
    /// @brief Process memory budget [MB].
    [[nodiscard]] double max_memory_mb() const { return max_memory_mb_; }

    /// @brief Distribute exact Hartree–Fock J/K over MPI_COMM_WORLD.
    ///
    /// Needs ATV_USE_MPI and initialized MPI; every rank calls the solve with the
    /// same settings and the complete molecular Frame.
    void set_mpi(bool enabled) { mpi_ = enabled; }
    /// @brief Whether J/K is distributed over MPI.
    [[nodiscard]] bool mpi() const { return mpi_; }

    /// @brief Write forces when a loop calls the method (default true, GHF false).
    ///        `calc_forces` always computes them.
    void set_compute_force(bool enabled) { compute_force_ = enabled; }
    /// @brief Whether a loop gets forces.
    [[nodiscard]] bool compute_force() const { return compute_force_; }

    /// @brief Extrapolate the density of the next MD step from the previous ones
    ///        (Kolafa's ASPC) and correct it with a loose SCF.
    /// @param order Order of the extrapolation.
    /// @param corrector_steps SCF iterations of the corrector.
    /// @param corrector_tol Energy threshold of the corrector [Hartree].
    /// @param fallback Run the full SCF when the corrector does not converge.
    void set_predictor(int order = 3, int corrector_steps = 2, double corrector_tol = 1e-4, bool fallback = true);

    /// @brief Forces on embedding sites from the last `calc_forces()` / nested force
    ///        evaluation [eV/Å]. Empty without point charges.
    /// @return Const reference to the republished site forces.
    const std::vector<cpu::EmbeddingForce>& embedding_site_forces() const override { return embed_site_forces_; }

    // ── QmEvaluator / EmbeddingEvaluator ─────────────────────
    std::string qm_evaluator_name() const override;
    void prepare(const cpu::BuildContext& qm_ctx) override;
    void evaluate(const cpu::LaunchContext& qm_ctx) override;
    cpu::EmbeddingEvaluator* as_embedding() override { return this; }
    void reset_history() override;
    std::vector<cpu::EmbeddingSite>& embedding_sites(std::size_t capacity) override
    {
        point_charges_.reserve(capacity);
        return point_charges_;
    }
    void set_site_self_energy(bool enabled) override { embed_self_energy_ = enabled; }

    /// @brief True when Car–Parrinello electronic dynamics is enabled (via wrapper).
    [[nodiscard]] bool is_cpmd() const { return cpmd_; }
    /// @brief True when XL-BOMD auxiliary-density dynamics is enabled.
    [[nodiscard]] bool is_xl_bomd() const { return xl_bomd_; }
    /// @brief XL-BOMD dissipation order K (meaningful when `is_xl_bomd()`).
    [[nodiscard]] int xl_bomd_order() const { return xl_bomd_k_; }

  private:
    /// @brief Fix the method identity; concrete methods set their defaults.
    /// @param basis Gaussian basis set.
    /// @param charge Molecular charge [e].
    MeanFieldMethod(BasisSet basis, int charge);
    MeanFieldMethod(MeanFieldMethod&&) noexcept;

    int requested_threads_ = 0;
    // ── Car–Parrinello molecular dynamics ──────────────
    /// @brief Propagate the occupied orbitals with a fictitious mass instead
    ///        of re-converging the SCF at every nuclear step (Car &
    ///        Parrinello, PRL **55**, 2471 (1985)).
    ///
    /// **Nested MD force slot only.** The electrons follow a nuclear
    /// trajectory, so there is nothing to propagate outside an MD loop:
    /// standalone `calc_energy()` / `calc_forces()` throw
    /// `std::logic_error`. Bind the method at `md::Phase::force` and let the
    /// integrator publish the timestep (`TimestepConsumer`).
    ///
    /// The first nested step is a cold seed: one full SCF (+ Born–Oppenheimer
    /// forces) whose converged occupied coefficients seed the propagator.
    /// Every later step is a fixed-density evaluation plus one electronic
    /// velocity-Verlet/RATTLE advance; `iterations()` is then 0.
    /// RHF/RKS propagate one channel at occ = 2; UHF/UKS propagate α and β
    /// independently at occ = 1 each. ROHF/ROKS/GHF are refused, as are the
    /// configuration rows listed on `validate_cpmd_config_`.
    ///
    /// `determinant()` is NOT refreshed on production steps: propagated
    /// orbitals have no canonical eigenvalues, so the published wavefunction
    /// stays that of the seed SCF.
    bool cpmd_ = false;

    /// @brief Fictitious electronic mass μ [a.u., electron-mass units].
    ///        Typical CPMD values are 10²–10³; the AO residual is stiffer
    ///        than a plane-wave one, so a too-large μ breaks adiabaticity.
    double cpmd_mu_ = 400.0;

    /// @brief Couple a Nosé–Hoover thermostat to the fictitious electronic
    ///        degrees of freedom (Blöchl & Parrinello, PRB **45**, 9413
    ///        (1992)). Empty (default) = NVE electrons.
    std::optional<electronic::ElectronicThermostat> cpmd_thermostat_;

    // ── Extended-Lagrangian BOMD ───────────────────────
    /// @brief Propagate an auxiliary density with its own equation of motion
    ///        and hand it to the SCF as the initial guess instead of reusing
    ///        the previous step's converged one (Niklasson et al.,
    ///        J. Chem. Phys. **130**, 214109 (2009)).
    ///
    /// Reusing the last density is not time-reversible, and the one-sided error pumps energy into the
    /// trajectory. The auxiliary density has its own (almost time-reversible) dynamics.
    /// Dimensionless flag; default false = plain Born–Oppenheimer.
    ///
    /// **Nested-MD state.** The auxiliary density is a dynamical variable on
    /// the nuclear clock: it advances exactly once per **converged nested**
    /// `calc_forces()` are allowed but leave the auxiliary history **untouched**, since a single
    /// point is
    /// not a step of the trajectory. An unconverged nested run drops the history.
    ///
    /// **Exclusive with the other guess owners.** `set_predictor(...)` (ASPC
    /// extrapolates the density) and `cpmd_` (Car–Parrinello propagates the
    /// coefficients) each answer "what is the density now", so combining
    /// either with `xl_bomd_` throws `std::invalid_argument` on the first
    /// nested entry (`GPWEvaluator::build` refuses the same pairs).
    ///
    /// Channel convention: RHF/RKS propagate the factor-2 total density in one
    /// channel; UHF/UKS/ROHF/ROKS propagate α and β independently; GHF
    /// propagates the single 2n-dimensional spinor density.
    bool xl_bomd_ = false;

    /// @brief XL-BOMD dissipation order K — history depth K+1 (dimensionless).
    ///
    /// (κ, α, c_k) are tabulated rows, not a formula: Table I of Niklasson et
    /// al. covers K ∈ [3, 9] and anything else throws `std::invalid_argument`
    /// (lookup table, no fallback). Default 5, the order `GPWEvaluator` ships.
    /// Changing it between runs re-seats the propagators (history dropped).
    int xl_bomd_k_ = 5;

  public:
    /// @brief XL-BOMD auxiliary-density propagation steps taken (one per
    ///        converged nested run). @return Count; 0 under BOMD.
    int xl_advances() const { return xl_advances_; }

    /// @brief Fictitious electronic kinetic energy T_e of the last CPMD step.
    /// @return T_e [eV]; 0 before any electron has moved (including the cold
    ///         seed step). Also published on `frame.meta[kEnergyElectronKinetic]`.
    double last_electronic_ke_ev() const { return last_te_ev_; }

    /// @brief Electronic Nosé–Hoover thermostat energy of the last CPMD step.
    /// @return E_therm [eV]; exactly 0 when `cpmd_thermostat_` is empty. Also
    ///         published on `frame.meta[kEnergyElectronThermostat]`.
    double last_electronic_thermostat_ev() const { return last_etherm_ev_; }

    /// @brief True when this method cannot run without the nuclear timestep
    ///        — i.e. exactly under Car–Parrinello (`TimestepConsumer`).
    bool timestep_required() const override { return cpmd_; }

    /// @brief Receive the nuclear MD timestep from the integrator
    ///        (`cpu::md::MD::build()` pushes it before any component builds).
    /// @param dt_fs Nuclear timestep [fs]; must be finite and > 0.
    /// @throws std::invalid_argument when `dt_fs` is not finite and > 0.
    void set_timestep(double dt_fs) override;

    ~MeanFieldMethod() override;
    MeanFieldMethod& operator=(MeanFieldMethod&&) = delete;
    MeanFieldMethod(const MeanFieldMethod&) = delete;
    MeanFieldMethod& operator=(const MeanFieldMethod&) = delete;

    /// @brief Nested budget defaults to the SCF iteration cap.
    BigInt default_budget() const override { return max_iter_; }

    /// @brief Nested force/energy slot: one full SCF (+ optional forces).
    /// @param ctx Parent Context (borrowed; status isolation is internal).
    /// @param f   System state.
    /// @param budget SCF iteration budget; <0 → `max_iter()`. A budget below
    ///        `max_iter()` asks for a truncated solve and accepts its result.
    /// @return SCF iterations actually executed.
    /// @throws std::runtime_error when the SCF does not converge within
    ///         `max_iter()`; nothing is written to `f`.
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& f, BigInt budget) override;

    /// @brief Nested build is deferred to first `drive_scf_` (needs geometry).
    void build_on(cpu::Runtime& rt) override;

    /// @brief Drop the method's private Plan and Runtime wiring.
    void destroy_on(cpu::Runtime& rt) override;

    /// @brief Run SCF on `frame` (driver loop). Integrals are private
    ///        workspace. Frame-out: always writes the eV energy to
    ///        `frame.meta[kEnergy]`; Hartree internals via `energy()`,
    ///        loop state via `converged()`/`stop_reason()`/`iterations()`,
    ///        wavefunction via `determinant()`.
    /// @param frame  Geometry (Å) + Z in the atomic_number column.
    /// @param guess  Optional density guess.
    /// @return Total energy [Hartree] and convergence record. An SCF that stops at
    ///         `max_iter()` returns its last iterate with `converged` false.
    /// @throws std::logic_error under Car–Parrinello — Car–Parrinello is a
    ///         nested-MD-force-slot method (there is no nuclear trajectory
    ///         for the electrons to follow at a standalone single point).
    ATV::electronic::EnergyResult calc_energy(Frame& frame, const SCFInitialGuess* guess = nullptr);
    /// @brief Const-geometry energy (does not write Frame meta or move
    ///        atoms). Results via `energy()`/`converged()`/`determinant()`.
    /// @param frame  Geometry; left untouched.
    /// @param guess  Optional density guess.
    /// @return As above.
    ATV::electronic::EnergyResult calc_energy(const Frame& frame, const SCFInitialGuess* guess = nullptr);

    /// @brief Analytic forces [eV/Å] after (or including) a fresh SCF.
    /// RHF with Cartesian g shells caps the DIIS residual tolerance at
    /// 1e-11 Hartree for forces, preserving tighter user settings.
    /// @param frame  Geometry; forces written to fx/fy/fz and energy to meta.
    /// @param guess  Optional density-matrix guess for the SCF (needed for
    ///               multi-minima / continuous FD paths such as ROHF Hessian).
    /// @return Forces + energy in eV / eV·Å⁻¹.
    /// @throws std::logic_error under Car–Parrinello (nested MD force slot only;
    ///         see `calc_energy`).
    /// @throws std::runtime_error when the SCF does not converge.
    GradientResult calc_forces(Frame& frame, const SCFInitialGuess* guess = nullptr);

    /// @brief The wavefunction of the most recent run (last iterate when not
    ///        converged). Empty (0 electrons, 0 orbitals) before any run.
    /// @return The owned Slater determinant (Hartree internals).
    const SlaterDeterminant& determinant() const { return *det_sp_; }
    /// @brief Total SCF energy of the most recent run.
    /// @return E_total [Hartree] (includes E_disp when `dispersion()` is set).
    double energy() const { return e_total_; }
    /// @brief DFT-D4 dispersion contribution of the most recent run.
    ///        Zero if that run had no D4 correction.
    /// @return E_disp [Hartree].
    double energy_disp() const { return e_disp_; }
    /// @brief VV10 part of `energy()` of the converged run; zero without `set_vv10`.
    /// @return Nonlocal correlation energy [Hartree].
    /// @throws std::logic_error without a converged result.
    [[nodiscard]] double nonlocal_energy() const;
    /// @brief SCF iterations executed by the most recent run.
    /// @return Iteration count (dimensionless).
    int iterations() const { return iterations_; }
    /// @brief DIIS residual measured by the last accepted SCF convergence check.
    /// @return Frobenius norm of the orthonormal commutator in Hartree for every Frame unit style.
    ///         Unrestricted methods combine both spin channels.
    /// @throws std::logic_error without a completed, converged SCF iteration.
    [[nodiscard]] double diis_error() const
    {
        if (!converged_stage_ || iterations_ == 0 || !has_result())
            throw std::logic_error("DIIS error requires a completed, converged SCF iteration");
        return converged_stage_->diis_error();
    }
    /// @brief Macro iterations the CIAH stepper executed in the most recent
    ///        run (0 when `soscf()` is off or never activated) — the count
    ///        comparable to a macro-cycle count of a second-order solver, since
    ///        each unit is one Fock build in Newton mode.
    /// @return SOSCF macro iteration count (dimensionless).
    int soscf_iterations() const { return soscf_stepper_ ? soscf_stepper_->macro_steps() : 0; }
    /// @brief The latest call converged and completed every requested epilogue.
    /// A failed call or a change to the grid, exact exchange override, UHF Hamiltonian
    /// or UHF occupation rule invalidates readiness. The determinant retains its last iterate.
    bool has_result() const { return *has_result_sp_; }

    /// @brief Observer handle (shared_ptrs survive driver ownership moves).
    /// @return Shared view of the last result, including the solved basis and ECP family.
    MeanFieldOutputs result_handle() const
    {
        return {det_sp_, ints_shells_sp_, has_result_sp_, ints_c2s_sp_, ints_ecp_sp_};
    }

    /// @brief Immutable XC provider retained by this method (null for HF/ROKS).
    /// @return Shared provider for independent geometry evaluations.
    const std::shared_ptr<const ATV::electronic::XcFunctional>& xc_functional() const { return xc_functional_; }

  private:
    /// @brief Admit a CPU molecular XC provider and retain its lifetime.
    /// @param functional Immutable provider. @param spin Method spin convention.
    /// @return Built-in identity or Custom for an external semi-local provider.
    xc::XCType select_functional_(std::shared_ptr<const ATV::electronic::XcFunctional> functional,
                                  ATV::electronic::XcSpin spin);
    std::shared_ptr<const ATV::electronic::XcFunctional> xc_functional_;

    /// @brief Take over every setting that the caller of `other` tuned, for a solve
    ///        at another geometry. Guess histories and the MOM reference stay behind.
    void copy_settings_(const MeanFieldMethod& other);

    // UHF and ROHF responses combine the retained determinant with the current Hamiltonian.
    // Keep this separate from stage rewiring because mixer changes leave the reference valid.
    void invalidate_open_shell_reference_()
    {
        if constexpr (std::is_same_v<Derived, UHF> || std::is_same_v<Derived, ROHF>)
            *has_result_sp_ = false;
    }

    /// @brief Set a value that the wired stages hold a copy of.
    template <typename Value>
    void set_(Value& member, const Value& value)
    {
        member = value;
        stages_stale_ = true;
    }

    /// @brief DIIS-error threshold that goes with an energy threshold.
    [[nodiscard]] double residual_tol_(double tol) const;

    /// @brief Stages are fixed in `ensure_driver_built_`; nothing is
    ///        user-suppliable, so there is nothing to validate.
    void validate_components() const override {}

    /// @brief Fixed by the concrete subclass (RHF/UHF/RKS/UKS).
    SpinType spin_ = SpinType::Restricted;
    MeanFieldType method_ = MeanFieldType::HF;
    xc::XCType xc_type_ = xc::XCType::LSDA;
    int n_alpha_ = 0;
    int n_beta_ = 0;

    /// @brief Set the occupied orbitals that follow from the electron count. The
    ///        open-shell methods have theirs from the constructor.
    virtual void resolve_occupation(int /*n_electrons*/) {}

    /// @brief Store the electrons of an open-shell method.
    /// @param method Class named in the message.
    /// @param excess_alpha The open shell must be α (ROHF, ROKS).
    /// @throws std::invalid_argument for a negative count, or β > α with `excess_alpha`.
    void set_electrons_(const char* method, int n_alpha, int n_beta, bool excess_alpha = false);

    /// @brief Materialize working-basis ERIs only for a post-HF consumer.
    void materialize_eri_();
    /// Borrow the current molecular RHF, UHF, ROHF or RKS Coulomb cache after convergence.
    [[nodiscard]] const internal::ExactJK* post_hf_coulomb_cache_() const;
    [[nodiscard]] const internal::ExactJK* response_exchange_() const;
    [[nodiscard]] const RealMatrix& post_hf_fitted_pairs_() const;

    /// @brief Non-owning view of this method's private integral **members**
    ///        (shells, S, c2s, dense ERI when materialized) for derived
    ///        post-run analyses (`Stability`, `TDA`). Not a bag type —
    ///        only binds refs to the expanded fields below. Never public.
    [[nodiscard]] internal::IntegralView integral_view_() const
    {
        return internal::IntegralView{
            ints_S_,
            ints_T_,
            ints_V_,
            ints_Hcore_,
            ints_W_,
            ints_ERI_,
            ints_V_nuc_,
            ints_n_basis_,
            ints_n_basis_cart_,
            *ints_c2s_sp_,
            ints_n_electrons_,
            *ints_ecp_sp_,
            ints_has_ecp_,
            ints_ecp_centers_,
            ints_embed_charges_,
            ints_embed_self_energy_,
            ints_external_field_,
            ints_solvent_eps_,
            ints_solvent_radii_scale_,
            ints_solvent_x_,
            ints_solvent_model_,
            ints_atoms_,
            *ints_shells_sp_,
            ints_shell_data_,
            ints_shell_atom_,
            central_jk_,
        };
    }

    // ── Settings ──────────────────────────────────────────────────────
    BasisSet basis_;
    int charge_;
    std::vector<int> ghost_atoms_;
    std::string ecp_;
    bool x2c_ = false;
    std::vector<cpu::EmbeddingSite> point_charges_;
    bool embed_self_energy_ = true;
    std::array<double, 3> external_field_{{0.0, 0.0, 0.0}};
    std::optional<D4> dispersion_;
    std::optional<double> exact_exchange_;
    bool vv10_ = false;
    double tol_ = 1e-9;
    std::optional<double> residual_;
    int max_iter_ = 100;
    int diis_history_ = 8;
    int diis_start_ = 1;
    MixerKind mixer_ = MixerKind::CDIIS;
    double mixer_switch_tol_ = 1e-2;
    double damping_ = 0.0;
    double level_shift_ = 0.0;
    double lindep_threshold_ = 1e-8;
    bool soscf_ = false;
    double soscf_start_ = 0.25;
    int soscf_max_micro_ = 12;
    double soscf_trust_ = 0.4;
    InitGuess init_guess_ = InitGuess::Auto;
    MomStyle mom_ = MomStyle::Off;
    RI ri_ = RI::None;
    AuxBasis aux_basis_ = AuxBasis::Def2JKFIT;
    Coulomb coulomb_ = Coulomb::Direct;
    int cfmm_order_ = 10;
    double cfmm_threshold_ = 1e-9;
    /// The same for every method: closed-shell UKS and ROKS equal RKS.
    GridLevel grid_level_ = GridLevel::Fine;
    int n_radial_ = 50;
    int n_angular_ = 110;
    double max_memory_mb_ = 4000.0;
    bool mpi_ = false;
    bool compute_force_ = true;
    bool stages_stale_ = false; ///< A setting changed after the stages took their copy.

    // ── Per-run SCF iteration state — plainly-named private members ────────────
    //
    // Not a state bag: each field is wired into a stage component by ctor
    // reference in `ensure_driver_built_` (const& reads, & writes), per the
    // driver-world ruling against `*Workspace` state bags. Object identity is
    // stable, so the per-run resize inside `drive_scf_` never invalidates a
    // bound reference; a move of the method drops the wiring
    // (`reset_built_driver_`) so the next `drive_scf_` re-binds against the
    // moved-to object's members — no dangling reference.
    RealMatrix S_;         ///< Overlap matrix (dimensionless).
    RealMatrix Hcore_;     ///< Core Hamiltonian [Hartree].
    RealMatrix X_;         ///< Orthogonalization transform.
    RealMatrix F_alpha_;   ///< α Fock matrix [Hartree].
    RealMatrix F_beta_;    ///< β Fock matrix [Hartree].
    RealMatrix J_;         ///< Coulomb matrix [Hartree].
    RealMatrix err_alpha_; ///< α DIIS error channel.
    RealMatrix err_beta_;  ///< β DIIS error channel.
    RealMatrix C_alpha_;   ///< α MO coefficients.
    RealMatrix C_beta_;    ///< β MO coefficients.
    RealVector eig_alpha_; ///< α orbital energies [Hartree].
    RealVector eig_beta_;  ///< β orbital energies [Hartree].
    RealMatrix P_alpha_;   ///< α density (old-in / new-out).
    RealMatrix P_beta_;    ///< β density (old-in / new-out).
    // ROHF-only channels (untouched in the other spin modes): the couple
    // stage preserves the physical spin Focks here (the density stage's
    // energy functional reads them, never F_eff) and publishes P_α+P_β for
    // the single-channel DIIS commutator.
    RealMatrix F_alpha_uncoupled_; ///< ROHF: true α Fock [Hartree].
    RealMatrix F_beta_uncoupled_;  ///< ROHF: true β Fock [Hartree].
    RealMatrix P_total_;           ///< ROHF: total density P_α + P_β.
    double e_total_ = 0;           ///< Total SCF energy [Hartree].
    double e_one_ = 0;             ///< One-electron energy [Hartree].
    double e_coulomb_ = 0;         ///< Coulomb (J) energy [Hartree].
    double e_nlc_ = 0;             ///< VV10 part of `e_xc_grid_` [Hartree].
    double e_xc_grid_ = 0;         ///< Grid XC energy [Hartree].
    double e_exact_exchange_ = 0;  ///< Hybrid exact-exchange energy [Hartree].
    /// Bound by `WithSolvent` only. Vacuum is eps 0.
    std::shared_ptr<const internal::FrozenPolarization> frozen_polarization_;
    double solvent_eps_ = 0.0;
    double solvent_radii_scale_ = 1.2;
    double solvent_x_ = 0.0;
    SolventModel solvent_model_ = SolventModel::CPCM;
    double e_solvent_ = 0;       ///< Continuum ΔG_el [Hartree] (0 when off).
    double e_disp_ = 0;          ///< DFT-D3(BJ)/D4 E_disp [Hartree] (0 when off).
    double e_pcm_fock_half_ = 0; ///< ½ Tr[V_pcm P] [Hartree] for energy peel.
    double int_n_alpha_ = 0;     ///< Grid-integrated α electron count.
    double int_n_beta_ = 0;      ///< Grid-integrated β electron count.
    double v_nuc_ = 0;           ///< Nuclear-repulsion energy [Hartree].
    int n_basis_ = 0;            ///< Basis dimension.
    int n_dropped_ = 0;          ///< Overlap eigen-directions dropped.
    int iter_ = 0;               ///< Current SCF iteration index.
    int diis_pairs_ = 0;         ///< DIIS history-size mirror.
    bool diis_active_ = false;   ///< DIIS extrapolating (≥ 2 vectors).
    bool restricted_ = false;    ///< spin_ == Restricted (per-run cache).
    bool is_hf_ = false;         ///< method_ == HF (per-run cache).

    // Keep the promoted orbitals for UKS root validation after the solve.
    SlaterDeterminant prepare_promotion_(int from, int to, SCFInitialGuess& seed,
                                         SlaterDeterminant::Spin spin = SlaterDeterminant::Spin::alpha)
    {
        using Spin = SlaterDeterminant::Spin;
        auto promoted = determinant().with_occupation(spin, from, to);
        seed.P_alpha = promoted.density(Spin::alpha);
        seed.P_beta = promoted.density(Spin::beta);
        seed.has_alpha = true;
        seed.has_beta = true;
        store_mom_reference_(promoted);
        return promoted;
    }

    /// @brief Undo a promotion when the scope ends: restore the occupation rule, and withdraw the
    ///        result unless the caller accepted the root.
    [[nodiscard]] auto promotion_scope_(Frame& frame, const bool& accepted)
    {
        return ATV::detail::ScopeExit([this, &frame, &accepted, style = mom_, alpha = std::move(mom_ref_C_alpha_),
                                       beta = std::move(mom_ref_C_beta_), energy = frame.meta.get(kEnergy),
                                       electronic = frame.meta.get(kEnergyElectronic)]() mutable {
            if (!accepted)
            {
                *has_result_sp_ = false;
                frame.meta.get(kEnergy) = energy;
                frame.meta.get(kEnergyElectronic) = electronic;
            }
            mom_ = style;
            mom_ref_C_alpha_ = std::move(alpha);
            mom_ref_C_beta_ = std::move(beta);
        });
    }

    void store_mom_reference_(const SlaterDeterminant& det);
    /// MOM/IMOM reference occupied MO columns (n × n_σ). Empty when
    /// `mom() == Off`. Updated in-place by DensityStage under MomStyle::MOM.
    RealMatrix mom_ref_C_alpha_;
    RealMatrix mom_ref_C_beta_;

    /// @brief What an SCF that misses its thresholds leaves behind.
    enum class Unconverged
    {
        accept, ///< Publish the last iterate; the caller reads `converged()`.
        retry,  ///< Publish nothing; the caller solves again.
        refuse, ///< Publish nothing and throw.
    };

    /// @brief Options selecting which of the shared entry behaviors apply.
    ///        Private, per-call — routing flags, not a config bag.
    struct DriveOpts
    {
        bool seed_only = false;    ///< Stop before the first Fock build.
        bool write_energy = false; ///< Write eV energy to `frame.meta`
                                   ///< (mutating entries; forces path writes
                                   ///< its own energy).
        bool forces = false;       ///< Compute + write analytic forces.
        int max_iter = -1;         ///< Budget override; <0 ⇒ `max_iter()`.
        double tol_override = -1;  ///< |ΔE| tol override; <0 ⇒ `tol()`.
        bool apply_aspc = true;    ///< ASPC front/back; false on recursive call.
        /// Read and update the plain last-density warm start. Independent of
        /// `apply_aspc`: a minimizer's line-search trial warm-starts (and
        /// leaves its density for the next solve) without touching the
        /// ASPC / XL histories.
        bool warm_start = true;
        bool nested = false; ///< Entered from an outer loop's force/energy
                             ///< slot (the nuclear clock ticks) — XL-BOMD
                             ///< propagates only on these entries.
        /// Accumulate (`+=`) into `kEnergy` / `kEnergyElectronic` / `kAtom_f*`
        /// instead of overwriting. True on the **in-plan** entry
        /// (`run_nested_erased`), where the hosting driver owns zeroing and
        /// this method is one co-author among however many sources the loop
        /// binds. False on the **standalone** entries (`calc_energy`, `forces`,
        /// post-HF forces): "the mutating entry always writes" is
        /// their documented Frame-out contract, and overwrite is the correct
        /// self-zeroing for a sole author that cannot have a co-author.
        bool accumulate = false;
        Unconverged unconverged = Unconverged::accept;
    };

    /// @brief THE funnel: guess ladder → prologue (per-run assembly) → Driver
    ///        loop → epilogue (de-shift / spin / result fill / energy /
    ///        forces) → propagator bookkeeping.
    ///
    ///        The guess is resolved **once**, by one ordered ladder — explicit
    ///        guess > XL-BOMD aux > ASPC prediction > last-density reuse — and
    ///        only the winning rung runs: an ASPC prediction that lost is
    ///        neither used nor corrected. ASPC record and the last-density
    ///        snapshot happen on every entry, gated on `opts.apply_aspc`
    ///        (false on the corrector/fallback recursion, so it never
    ///        re-enters); the XL advance additionally needs `opts.nested`.
    /// @param frame Geometry; mutated only on the mutating entries.
    /// @param guess Optional density guess.
    /// @param opts  Which shared behaviors apply on this entry.
    void drive_scf_(Frame& frame, const SCFInitialGuess* guess, const DriveOpts& opts);

    /// @brief Validate solvent and nonlocal correlation requests before the SCF starts.
    void check_drive_options_(const DriveOpts& opts) const;

    /// @brief The guess ladder of drive_scf_: the highest rung that is available wins.
    /// @param storage Receives a density that comes from this method's history.
    /// @param predicted Set when the predictor made the guess, which asks for a corrector.
    /// @return `guess`, `&storage`, or null for a cold start.
    [[nodiscard]] const SCFInitialGuess* resolve_guess_(const SCFInitialGuess* guess, const DriveOpts& opts,
                                                        SCFInitialGuess& storage, bool& predicted) const;

    /// @brief Core SCF (no ASPC wrapper) — used by drive_scf_ after ASPC
    ///        front-end resolves the density guess.
    void drive_scf_core_(Frame& frame, const SCFInitialGuess* guess, const DriveOpts& opts);

    // The steps of drive_scf_core_, in the order in which it calls them.

    /// @brief Run the cold-start prologue on a fresh method, isolated from solve history.
    void cold_start_(const MeanFieldMethod& source, const Frame& frame, RealMatrix* overlap);

    /// @brief Seed-only runs: overlap and shells for a projected guess instead of all integrals.
    /// @return False when the full integrals are needed.
    bool prepare_projection_(const Frame& frame);
    /// @brief Throw for the option combinations and occupations this method cannot run.
    void refuse_unsupported_(const internal::IntegralView& ints) const;
    /// @brief Fold point charges and the external field into the core Hamiltonian and nuclear energy.
    void apply_environment_(const internal::IntegralView& ints);
    void prepare_solvent_(const internal::IntegralView& ints);
    /// @param dropped Optional count of the linearly dependent columns that were removed.
    [[nodiscard]] RealMatrix orthogonalizer_(const RealMatrix& S, int* dropped) const;
    [[nodiscard]] std::pair<RealVector, RealMatrix> diagonalize_(const RealMatrix& F) const;
    void initialize_orbitals_(const internal::IntegralView& ints, const SCFInitialGuess* guess,
                              internal::RhfSymmetry* symmetry, bool projection_only, bool seed_only);
    void seed_spinor_density_(const internal::IntegralView& ints, const SCFInitialGuess* guess);
    void seed_density_(const internal::IntegralView& ints, const SCFInitialGuess* guess, bool seed_only);
    /// @param host Parent runtime of a nested solve, null for a standalone one.
    /// @return Number of iterations.
    int run_loop_(Frame& frame, cpu::Runtime* host, int budget);
    [[nodiscard]] bool level_shift_active_() const;
    /// @brief Orbitals and energies that diagonalize the unshifted, unmixed Fock matrix.
    void canonicalize_converged_(const internal::IntegralView& ints);
    void publish_determinant_();
    void compute_gradient_(const Frame& frame, bool did_converge);
    void publish_forces_(Frame& frame, bool accumulate) const;

    /// @brief Rebuild private integral **members** at the current geometry
    ///        and resolve occupation — shared by `drive_scf_core_` and
    ///        `cpmd_step_`. Returns a view bound to those members.
    /// @param frame Geometry [Å]; already position-guarded by the caller.
    /// @param compute_pvp When true, assemble ⟨∇|V|∇⟩ (x2c).
    internal::IntegralView rebuild_integrals_(const Frame& frame, bool compute_pvp);

    /// @brief Lazily wire the five stages + `ScfConverged` and compile the Plan.
    ///        Deferred to first `drive_scf_` so member config (grid, level
    ///        shift, xc) is finalized before the stages bind references to the
    ///        method's members. Idempotent, and self-healing after a move: if
    ///        the object was relocated since it wired (detected via
    ///        `wired_self_`), it drops the stale wiring and rebinds to `this`.
    void ensure_driver_built_();

    /// @brief Drop the wired stages + their Plan / criterion registration and
    ///        clear `driver_built_`, so the next `drive_scf_` rebuilds. Invoked
    ///        when a move leaves the stages bound to a stale address.
    void reset_built_driver_();

    // ── Private integral members (expanded fields — not a freestanding bag) ─
    // Host AO matrices / shells / env retained across the SCF loop and post-HF.
    // Handles obtained before a solve share its shells, transform and resolved ECP family.
    xt::xtensor<double, 2> ints_S_;
    xt::xtensor<double, 2> ints_T_;
    xt::xtensor<double, 2> ints_V_;
    xt::xtensor<double, 2> ints_Hcore_;
    xt::xtensor<double, 2> ints_W_;
    xt::xtensor<double, 4> ints_ERI_;
    double ints_V_nuc_ = 0;
    int ints_n_basis_ = 0;
    int ints_n_basis_cart_ = 0;
    int ints_n_electrons_ = 0;
    std::shared_ptr<std::string> ints_ecp_sp_{std::make_shared<std::string>()};
    bool ints_has_ecp_ = false;
    std::vector<internal::EcpCenter> ints_ecp_centers_;
    std::vector<cpu::EmbeddingSite> ints_embed_charges_;
    bool ints_embed_self_energy_ = true;
    std::array<double, 3> ints_external_field_{{0.0, 0.0, 0.0}};
    double ints_solvent_eps_ = 0;
    double ints_solvent_radii_scale_ = 1.2;
    double ints_solvent_x_ = 0;
    SolventModel ints_solvent_model_ = SolventModel::CPCM;
    std::vector<native::Atom> ints_atoms_;
    std::shared_ptr<std::vector<native::Shell>> ints_shells_sp_{std::make_shared<std::vector<native::Shell>>()};
    std::vector<std::vector<double>> ints_shell_data_;
    std::vector<int> ints_shell_atom_;
    const internal::ExactJK* central_jk_ = nullptr;
    std::shared_ptr<xt::xtensor<double, 2>> ints_c2s_sp_{std::make_shared<xt::xtensor<double, 2>>()};

    // Determinant slot is stable (handle-before-run contract).
    std::shared_ptr<SlaterDeterminant> det_sp_{
        std::make_shared<SlaterDeterminant>(RealMatrix{}, RealVector{}, RealVector{}, 0)};
    std::shared_ptr<bool> has_result_sp_{std::make_shared<bool>(false)};
    int iterations_ = 0; ///< SCF iterations executed by the most recent run.

    /// Continuum (C-PCM / COSMO / IEF-PCM) private workspace (null when
    /// solvent_eps == 0). Built in drive_scf_core_ before the loop;
    /// FockStage borrows the raw pointer.
    std::unique_ptr<internal::Pcm> pcm_;

    // Stage components (heap-owned; borrowed into the Plan by add_ref). Null
    // until ensure_driver_built_ wires them to this method's members.
    std::unique_ptr<FockStage> fock_stage_;
    std::unique_ptr<RohfCoupleStage> rohf_couple_stage_;
    std::unique_ptr<MixStage> mix_stage_;
    std::unique_ptr<DiagonalizeStage> diag_stage_;
    std::unique_ptr<DensityStage> density_stage_;
    std::unique_ptr<ScfConverged> converged_stage_;
    /// CIAH workspace (DIISMixer precedent: internal class, not a
    /// Component); null unless `soscf()` was set when the driver wired.
    std::unique_ptr<internal::SOSCFStepper> soscf_stepper_;
    /// SOSCF activation latch: set by MixStage when max|DIIS error| falls
    /// under `soscf_start()`, read by DiagonalizeStage; reset each run.
    bool soscf_active_ = false;
    bool driver_built_ = false;
    /// Address the stages were wired to; a mismatch on `this` flags a move.
    const void* wired_self_ = nullptr;
    /// Parent Runtime of a nested mount (`build_on`); the SCF stage plan runs
    /// on it instead of a private backend. Null for standalone entries.
    cpu::Runtime* host_runtime_ = nullptr;
    /// The stage plan is registered on `host_runtime_` for the solve in
    /// progress (built at its start, released at its end or on unwind).
    bool host_registered_ = false;
    /// @brief Release the stage plan from the parent Runtime, if registered.
    void release_host_plan_();

    // Most recent analytic gradient (forces() return + force-slot write).
    GradientResult last_grad_;
    /// Republished from `last_grad_.embedding_forces` after each force eval.
    std::vector<cpu::EmbeddingForce> embed_site_forces_;

    // ── Car–Parrinello state (cpmd = true only) ───────────────────────
    /// Occupied-orbital propagators: α always, β only for UHF/UKS. Engaged
    /// (`ready()`) from the cold seed onward; `std::nullopt` under BOMD.
    std::optional<electronic::Cpmd> cpmd_alpha_;
    std::optional<electronic::Cpmd> cpmd_beta_;
    double cpmd_dt_fs_ = 0;     ///< Nuclear timestep pushed by the integrator [fs].
    double last_te_ev_ = 0;     ///< Last fictitious T_e [eV].
    double last_etherm_ev_ = 0; ///< Last electronic thermostat energy [eV].

    /// @brief Refuse every configuration whose CPMD semantics are not
    ///        productized, before any electron moves.
    ///
    /// Static combinations (spin shape, competing propagator, Fock builds the
    /// CPMD gradient does not cover, energy terms with no force counterpart)
    /// throw `std::invalid_argument`; state discovered while driving (a
    /// near-singular overlap at the seed) throws `std::runtime_error` from
    /// `cpmd_seed_`.
    /// @throws std::invalid_argument on ROHF/ROKS/GHF, ASPC predictor, RI,
    ///         x2c, solvent, MOM, SOSCF, point charges, external field,
    ///         d4, or invalid μ / thermostat parameters.
    void validate_cpmd_config_() const;

    /// @brief Seed the propagators from the just-converged occupied
    ///        coefficients (S-orthonormal by construction).
    /// @throws std::runtime_error when the seed SCF has no usable
    ///         wavefunction or dropped overlap directions (`n_dropped_ > 0`).
    void cpmd_seed_();

    // ── Extended-Lagrangian BOMD state (xl_bomd = true only) ──────────
    /// Auxiliary-density propagators: `xl_alpha_` always (the factor-2 total
    /// density when restricted, the spinor density under GHF, the α channel
    /// otherwise), `xl_beta_` only where an independent β density exists
    /// (UHF/UKS/ROHF/ROKS). Constructed on the first nested entry, `nullopt`
    /// under BOMD.
    std::optional<electronic::XlBomd> xl_alpha_;
    std::optional<electronic::XlBomd> xl_beta_;
    int xl_advances_ = 0; ///< Auxiliary propagations taken (public witness).

    /// @brief Refuse the configurations that give XL-BOMD a second guess owner
    ///        and construct the propagators, before any electron moves.
    ///
    /// Called on every nested entry and idempotent: it constructs (or, after a
    /// change of `xl_bomd_k_`, re-seats) the propagators exactly when `xl_bomd_` is
    /// set, and drops them when it is not. Construction is where the Table-I
    /// order is validated, so a bad K is reported before an SCF is spent
    /// rather than after the first converged solve.
    /// @throws std::invalid_argument on `xl_bomd_` with the ASPC predictor, on
    ///         `xl_bomd_` with `cpmd_`, or on `xl_bomd_k_` outside [3, 9].
    void engage_xl_bomd_();

    /// @brief One production Car–Parrinello step: rebuild integrals at the
    ///        new geometry, transport C under the new metric, evaluate the
    ///        energy and forces at the propagated density, then advance the
    ///        electrons one velocity-Verlet/RATTLE step.
    /// @param frame Geometry in / forces + energies out (accumulated with
    ///        `+=`, since MD zeroes them at `pre_force`).
    /// @param advance_electrons False for force preparation: evaluate a copy
    ///        of the electronic state without transport/history mutations.
    void cpmd_step_(Frame& frame, bool advance_electrons);

    void clear_density_history_();
    /// @brief Forget the densities of earlier geometries unless @p frame has the same nuclei.
    void match_history_(const Frame& frame);

    // ASPC (density extrapolation across outer MD steps)
    bool use_predictor_ = false;
    int corrector_steps_ = 2;
    double corrector_tol_ = 1e-4;
    bool fallback_full_scf_ = true;
    std::unique_ptr<electronic::ASPCPredictor> aspc_alpha_;
    std::unique_ptr<electronic::ASPCPredictor> aspc_beta_;
    std::vector<int> history_nuclei_; ///< atomic numbers that the densities below belong to.
    bool has_last_density_ = false;
    xt::xtensor<double, 2> last_P_alpha_;
    xt::xtensor<double, 2> last_P_beta_;
};

} // namespace scf
} // namespace ATV::cpu
