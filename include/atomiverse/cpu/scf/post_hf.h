/// @file cpu/scf/post_hf.h
/// @brief Post-HF correlation types. They are not methods of `MeanFieldMethod`.
///
/// A correlation method is an object of its own, not a member of the SCF class:
/// `MP2`, `CCSD` (with the (T) correction and the EOM excitations), `CC2`,
/// `CASCI`, `CASSCF` and `NEVPT2`. The coupled-cluster iterations are
/// `Driver<cc::Phase>`; the macro iteration of CASSCF is `Driver<mc::Phase>`.
///
/// Each type holds a reference to a concrete mean-field method (`RHF`, `UHF`,
/// `ROHF`, `RKS`, …) and drives `calc_energy` itself. `MeanFieldMethod` keeps SCF
/// `calc_energy` / `calc_forces` only.
#pragma once
#include <array>
#include <cmath>
#include <optional>
#include <vector>

#include <memory>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/casci.h"
#include "atomiverse/cpu/scf/casscf.h"
#include "atomiverse/cpu/scf/cc2.h"
#include "atomiverse/cpu/scf/ccsd.h"
#include "atomiverse/cpu/scf/ccsd_density.h"
#include "atomiverse/cpu/scf/eom_cc2.h"
#include "atomiverse/cpu/scf/eom_ea_ccsd.h"
#include "atomiverse/cpu/scf/eom_ee_ccsd.h"
#include "atomiverse/cpu/scf/eom_ip_ccsd.h"
#include "atomiverse/cpu/scf/eom_sf_ccsd.h"
#include "atomiverse/cpu/scf/fci.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/scf/internal/correlation_controls.h"
#include "atomiverse/cpu/scf/mp2.h"
#include "atomiverse/cpu/scf/mp3.h"
#include "atomiverse/cpu/scf/mp4.h"
#include "atomiverse/cpu/scf/nevpt2.h"
#include "atomiverse/cpu/scf/qd_nevpt2.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include <type_traits>

namespace ATV::cpu::scf
{
class RHF;
class ROHF;
class UHF;
class GHF;

/// @brief Canonical MP2 on a mean-field reference.
///
/// `set_frozen` and `set_spin_scaling` choose what the correlation sum counts.
/// Closed-shell `RHF`/`RKS` → RMP2 or RI-MP2; `UHF` → UMP2 or RI-UMP2; `ROHF` → ROMP2.
/// Real canonical GHF gives an all-electron GMP2 energy without fitting or spin scaling.
/// Fitted UHF uses all electrons and reuses the J or JK fit for the energy [Hartree].
/// `calc_forces` requires unfitted, unscaled, all-electron RHF, UHF or diagonal ROHF.
/// @tparam Method Concrete mean-field type (`RHF`, `UHF`, `ROHF`, `RKS`, …).
template <typename Method>
class MP2
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method (not copied).
    explicit MP2(Method& mf);

    /// @brief Exclude the lowest occupied orbitals from the correlation sum.
    /// @param frozen Spatial orbitals (>= 0, default 0). Open shells and forces need 0.
    void set_frozen(int frozen)
    {
        internal::check_frozen("MP2", frozen);
        if constexpr (std::is_same_v<Method, GHF>)
        {
            if (frozen != 0)
                throw std::invalid_argument("GMP2 requires all electrons (frozen=0)");
        }
        frozen_ = frozen;
    }

    /// @brief Rotate each ROHF spin's occupied and virtual spaces separately and include singles.
    /// @param enabled True for semicanonical orbitals. False (default) uses shared orbitals and doubles only.
    void set_semicanonical(bool enabled)
        requires std::is_same_v<Method, ROHF>
    {
        semicanonical_ = enabled;
    }

    /// @brief ROHF orbital convention.
    /// @return True for semicanonical doubles plus unscaled singles.
    [[nodiscard]] bool semicanonical() const
        requires std::is_same_v<Method, ROHF>
    {
        return semicanonical_;
    }

    /// @brief Scale the two spin channels of the doubles energy. Singles retain unit weight.
    ///        SCS is (1.2, 1/3), SOS is (1.3, 0), a double hybrid takes
    ///        `xc::hybrid_pt2_fraction` for both. Forces need (1, 1).
    /// @param opposite Opposite-spin scale (finite, dimensionless, default 1).
    /// @param same Same-spin scale (finite, dimensionless, default 1).
    void set_spin_scaling(double opposite, double same)
    {
        internal::check_spin_scaling("MP2", opposite, same);
        if constexpr (std::is_same_v<Method, GHF>)
        {
            if (opposite != 1. || same != 1.)
                throw std::invalid_argument("GMP2 requires unit spin scaling");
        }
        os_scale_ = opposite;
        ss_scale_ = same;
    }

    /// @brief Frozen occupied spatial orbitals.
    [[nodiscard]] int frozen() const { return frozen_; }
    /// @brief Opposite-spin scale (dimensionless).
    [[nodiscard]] double os_scale() const { return os_scale_; }
    /// @brief Same-spin scale (dimensionless).
    [[nodiscard]] double ss_scale() const { return ss_scale_; }

    /// @brief Fresh SCF on `mf`, then MP2; writes correlated Frame energy [eV].
    ///        The bound mean-field method retains its reference energy [Hartree].
    /// @param frame Geometry [Å]; kEnergy overwritten with MP2 total [eV].
    /// @param guess Optional density guess for the reference SCF.
    /// @return Correlation and total energy [Hartree].
    MP2Result calc_energy(Frame& frame, const SCFInitialGuess* guess = nullptr);

    /// @brief Solve molecular HF and unscaled all-electron canonical MP2 once.
    /// @param frame Geometry in run units. Receives the correlated total in run units.
    /// @param order 1 for the one-body density, 2 to include dense pair blocks (8 n_AO⁴ bytes each).
    /// @param guess Optional starting density for HF.
    /// @return MP2 energies [Hartree] and unrelaxed AO densities (dimensionless).
    MP2DensityResult calc_density(Frame& frame, int order = 1, const SCFInitialGuess* guess = nullptr)
        requires(std::is_same_v<Method, RHF> || std::is_same_v<Method, UHF>);

    /// @brief Nuclear forces on E_HF + E_corr. RHF and UHF use analytic gradients.
    ///        Diagonal ROMP2 reconverges the shared orbitals at ±1e-4 Bohr per coordinate.
    /// @param frame Geometry in run units. Receives forces and correlated energy in run units.
    /// @param guess Optional density guess for the reference SCF.
    /// @return Forces [eV/Å] and total MP2 energy [eV].
    GradientResult calc_forces(Frame& frame, const SCFInitialGuess* guess = nullptr);

  private:
    template <typename>
    friend class Hessian;
    Method* mf_ = nullptr;
    int frozen_ = 0;
    bool semicanonical_ = false;
    double os_scale_ = 1.0;
    double ss_scale_ = 1.0;
};

/// @brief Closed-shell MP3. Mirrors a post-HF object on an RHF reference (the
///        energy kernel is unchanged).
template <typename Method>
class MP3
{
  public:
    explicit MP3(Method& mf);
    /// @brief Exclude the lowest occupied orbitals from the correlation sum.
    /// @param frozen Spatial orbitals (>= 0, default 0).
    void set_frozen(int frozen)
    {
        internal::check_frozen("MP3", frozen);
        frozen_ = frozen;
    }
    /// @brief Frozen occupied spatial orbitals.
    [[nodiscard]] int frozen() const { return frozen_; }
    /// @param frame Geometry [Å].
    /// @param guess Optional density guess for the reference SCF.
    /// @return MP3 correlation pieces [Hartree].
    MP3Result calc_energy(Frame& frame, const SCFInitialGuess* guess = nullptr);

  private:
    Method* mf_ = nullptr;
    int frozen_ = 0;
};

/// @brief Closed-shell MP4(SDTQ) on an RHF reference.
template <typename Method>
class MP4
{
  public:
    explicit MP4(Method& mf);
    /// @brief Exclude the lowest occupied orbitals from the correlation sum.
    /// @param frozen Spatial orbitals (>= 0, default 0).
    void set_frozen(int frozen)
    {
        internal::check_frozen("MP4", frozen);
        frozen_ = frozen;
    }
    /// @brief Frozen occupied spatial orbitals.
    [[nodiscard]] int frozen() const { return frozen_; }
    /// @param frame Geometry [Å].
    /// @param guess Optional density guess for the reference SCF.
    /// @return MP4 correlation pieces [Hartree].
    MP4Result calc_energy(Frame& frame, const SCFInitialGuess* guess = nullptr);

  private:
    Method* mf_ = nullptr;
    int frozen_ = 0;
};

/// @brief Tiny full CI on an RHF reference.
template <typename Method>
class FCI
{
  public:
    /// @brief Borrow a closed-shell RHF reference.
    /// @param mf Reference that must outlive this calculation.
    explicit FCI(Method& mf);
    /// @brief Choose the lowest roots to retain on subsequent calls.
    /// @param n_states Root count including the ground state (1 to 2000, default 1).
    void set_n_states(int n_states)
    {
        internal::check_ci_states(n_states);
        n_states_ = n_states;
    }
    /// @brief Configured number of roots, including the ground state.
    [[nodiscard]] int n_states() const { return n_states_; }
    /// @brief Determine the lowest full-CI roots on fixed RHF orbitals.
    /// @param frame Geometry [Å]. Drives a fresh SCF, then the CI.
    /// @param n_states Optional one-call override. The count cannot exceed the number of determinants.
    /// @return Total energies [Hartree], multiplicities and ground-state correlation [Hartree].
    FCIResult calc_energy(Frame& frame, std::optional<int> n_states = std::nullopt);

  private:
    Method* mf_ = nullptr;
    int n_states_ = 1;
};

/// @brief Closed-shell CASCI.
template <typename Method>
class CASCI
{
  public:
    /// @brief Borrow a closed-shell RHF reference.
    /// @param mf Reference that must outlive this calculation.
    explicit CASCI(Method& mf);
    /// @brief Choose the lowest roots to retain on subsequent calc_energy calls.
    /// @param n_states Root count including the ground state (1 to 2000, default 1).
    void set_n_states(int n_states)
    {
        internal::check_ci_states(n_states);
        n_states_ = n_states;
    }
    /// @brief Configured number of roots, including the ground state.
    [[nodiscard]] int n_states() const { return n_states_; }
    /// @brief Converge RHF and diagonalize at fixed orbitals.
    /// With RI-J or RI-JK, reuse the RHF fit for both Coulomb and exchange in
    /// the core and active Hamiltonian. Otherwise use exact two-electron integrals.
    /// @param frame Geometry [Å]. Energy remains the RHF total in Frame units.
    /// @param ncas Active spatial orbitals.
    /// @param nelecas Active electrons (even, closed-shell).
    /// @param n_states Optional one-call override. The count cannot exceed the number of determinants.
    /// @return Total energies [Hartree], multiplicities and ground-state active and correlation energies [Hartree].
    CASCIResult calc_energy(Frame& frame, int ncas, int nelecas, std::optional<int> n_states = std::nullopt);
    /// @brief Ground-state forces including canonical RHF orbital response.
    /// @param frame Isolated geometry. Receives CASCI energy and forces in Frame units.
    /// @param ncas Active spatial orbitals.
    /// @param nelecas Active electrons (even, closed-shell).
    /// @return Total energy [eV] and nuclear forces [eV/Å].
    GradientResult calc_forces(Frame& frame, int ncas, int nelecas);

  private:
    Method* mf_ = nullptr;
    int n_states_ = 1;
};

/// @brief Restricted CASSCF at the reference spin projection.
///
/// The orbital macro-iteration is `cpu::Driver<mc::Phase>` (`rotate →
/// casci → gradient → check`). The constructor mounts the stages with
/// `on(phase).add`. `OrbitalGradientConverged` requires
/// `ConvergenceMetrics::residual` to be below `tol()`. Unweighted RHF and ROHF with
/// equal populations publish max |g_pq|, where g_pq = 2(F_pq - F_qp).
/// ROHF with unequal populations and weighted RHF publish the Euclidean norm of the packed antisymmetric generalized
/// Fock matrix F - F^T, counting each nonredundant orbital pair once.
///
/// Orbital rotations use inverse BFGS with a local symmetric rank-one update
/// for resolved negative curvature.
///
/// The active space and the root weights are constructor arguments.
/// `calc_energy(Frame&)` drives the reference SCF, then overwrites `kEnergy`
/// with the correlated total [eV]. Hartree stays on `CASSCFResult`.
/// Standalone forces require a stationary single root on RHF.
/// @tparam Method Concrete mean-field type (`RHF` or `ROHF`). The reference is
///         not owned and must outlive `*this`.
template <typename Method>
class CASSCF : public cpu::Driver<ATV::mc::Phase>
{
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Bind a mean-field reference and an active space.
    /// @param mf Mean-field method (not copied).
    /// @param ncas Active spatial orbitals.
    /// @param nelecas Active electrons. Removing the excess alpha electrons
    ///        must leave a nonnegative even count. Each inactive pair removes
    ///        one electron of each spin, fixing M_S but not total spin.
    explicit CASSCF(Method& mf, int ncas, int nelecas);

    /// @brief Optimize common orbitals for the lowest Ms=0 roots.
    /// @param mf Borrowed closed-shell RHF reference.
    /// @param ncas Active spatial orbitals.
    /// @param nelecas Even number of active electrons.
    /// @param weights Nonnegative root weights summing to one (dimensionless).
    CASSCF(Method& mf, int ncas, int nelecas, std::vector<double> weights);

    /// @brief Drop the orbital plan while its stage storage is alive.
    ~CASSCF() override;

    CASSCF(const CASSCF&) = delete;
    CASSCF& operator=(const CASSCF&) = delete;
    CASSCF(CASSCF&&) = delete;
    CASSCF& operator=(CASSCF&&) = delete;

    /// @brief Set the tolerance on the orbital gradient.
    /// @param tol Bound [Hartree] (> 0) on max |g_pq|, or on the Euclidean norm
    ///        of the packed antisymmetric generalized Fock matrix for unequal spin
    ///        populations or weights. Defaults to `max(mf.tol, 1e-8)`, or 1e-8 with weights.
    void set_convergence(double tol);
    /// @brief Set the macro-iteration cap.
    /// @param max_iter Cap (>= 1). Not set, it is 50, or 500 with weights.
    void set_max_iter(int max_iter);

    /// @brief Active spatial orbitals.
    [[nodiscard]] int ncas() const { return ncas_; }
    /// @brief Active electrons at the reference spin projection.
    [[nodiscard]] int nelecas() const { return nelecas_; }
    /// @brief Root weights, empty for a single root.
    [[nodiscard]] const std::vector<double>& weights() const { return weights_; }
    /// @brief Orbital-gradient tolerance [Hartree].
    [[nodiscard]] double tol() const;
    /// @brief Macro-iteration cap.
    [[nodiscard]] int max_iter() const { return max_iter_.value_or(weights_.empty() ? 50 : 500); }

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }

    /// @brief Nested force evaluations are unsupported.
    bool provides_force() const override { return false; }

    /// @brief Whole-molecule evaluator.
    bool requires_full_frame() const override { return true; }

    /// @brief Nested budget is the macro-iteration cap.
    /// @return `max_iter()` [dimensionless].
    BigInt default_budget() const override { return max_iter(); }

    /// @brief Orbital stages do not assemble nuclear forces.
    /// @return False.
    bool phase_wants_forces(ATV::mc::Phase /*unused*/) const override { return false; }

    /// @brief Fresh SCF on the reference, then the orbital macro-iteration.
    /// @param frame Geometry [Å]. Overwrites `kEnergy` with E_CASSCF [eV].
    /// @return Total and correlation energy [Hartree].
    /// @throws std::invalid_argument if the reference is neither RHF nor
    ///         ROHF, the SCF did not converge, or the orbital gradient did
    ///         not fall under `tol()`.
    CASSCFResult calc_energy(Frame& frame);

    /// @brief Same solve, without writing `frame`.
    /// @param frame Geometry [Å], read only.
    /// @return Total and correlation energy [Hartree].
    CASSCFResult calc_energy(const Frame& frame);
    /// @brief Analytic single-root forces for Cartesian RHF orbitals.
    /// @param frame Molecular geometry in run units. Receives energy and forces.
    /// @return Total energy [eV] and forces [eV/Å].
    GradientResult calc_forces(Frame& frame);

    /// @brief One CASSCF on the parent's Runtime.
    ///
    /// Energy is accumulated onto `kEnergy` [eV]. A parent that requests
    /// forces is refused: only standalone gradients are supported.
    /// @param ctx Parent context. Loop status is restored on exit.
    /// @param frame Parent frame.
    /// @param budget Macro iterations; `<= 0` uses `max_iter()`.
    /// @return Iterations the orbital driver walked.
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget) override;

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    template <typename>
    friend class NEVPT2;
    template <typename>
    friend class QDNEVPT2;
    template <typename Result, typename Action>
    Result perturb(Frame& frame, Action contract);
    enum class Write
    {
        None,
        Overwrite,
        Accumulate
    };
    struct Loop;
    struct PriorEnergy
    {
        bool energy = false;
        double energy_v = 0.0;
        bool electronic = false;
        double electronic_v = 0.0;
    };

    /// @brief SCF total that was on the frame before the reference method's
    /// `calc_energy`.
    static PriorEnergy capture(const Frame& frame);
    /// @brief Write the correlated total [eV] over or onto the saved value.
    static void store_energy(Frame& frame, double e_ev, Write write, const PriorEnergy& prior);

    /// @brief RHF or ROHF. `what` names the throwing entry.
    void require_reference(const char* what) const;

    /// @brief Reference SCF, then the orbital driver. A null `nested`
    ///        walks this object's Runtime; otherwise `Driver::run_nested`
    ///        on the parent.
    CASSCFResult solve(Frame& frame, Write write, int cap, cpu::Context* nested, GradientResult* gradient = nullptr);
    /// @brief Drive an open orbital cycle while its caller retains the state.
    CASSCFResult iterate(Frame& frame, Write write, int cap, cpu::Context* nested, const PriorEnergy& prior);
    /// @brief Read the cycle the criterion accepted and write energy if asked.
    CASSCFResult finish(Frame& frame, int executed, int cap, Write write, const PriorEnergy& prior);

    Method* mf_ = nullptr;
    int ncas_;
    int nelecas_;
    std::vector<double> weights_;
    std::optional<double> tol_;
    std::optional<int> max_iter_;
    std::unique_ptr<Loop> loop_;
    int executed_ = 0;
};

/// @brief Strongly contracted NEVPT2 on a state-specific closed-shell CASSCF reference.
template <typename Method>
class NEVPT2
{
  public:
    /// @brief Borrow the mean-field method for subsequent runs.
    /// @param mf Closed-shell RHF instance that outlives this object.
    explicit NEVPT2(Method& mf);
    /// @brief Solve RHF and CASSCF, then contract the eight external classes.
    /// @param frame Geometry [Å]. Retains the RHF energy in Frame units.
    /// @param ncas Active spatial orbitals.
    /// @param nelecas Active electrons (even, closed-shell).
    /// @return NEVPT2 total and PT2 correlation [Hartree].
    NEVPT2Result calc_energy(Frame& frame, int ncas, int nelecas);

  private:
    Method* mf_ = nullptr;
};

/// @brief Hermitian quasi-degenerate strongly contracted NEVPT2 on common orbitals.
template <typename Method>
class QDNEVPT2
{
  public:
    /// @brief Optimize the ensemble of the lowest Ms=0 roots on each call.
    /// @param mf Closed-shell RHF reference that outlives this method.
    /// @param ncas Number of active spatial orbitals.
    /// @param nelecas Even number of active electrons.
    /// @param weights Nonnegative orbital weights summing to one. Zero excludes a root from the model.
    QDNEVPT2(Method& mf, int ncas, int nelecas, std::vector<double> weights);
    /// @brief Number of active spatial orbitals.
    [[nodiscard]] int ncas() const { return reference_.ncas(); }
    /// @brief Number of active electrons.
    [[nodiscard]] int nelecas() const { return reference_.nelecas(); }
    /// @brief Orbital weights in CAS root order, including zeros for omitted roots.
    [[nodiscard]] const std::vector<double>& weights() const { return reference_.weights(); }
    /// @brief Solve the reference and mix the positive-weight roots.
    /// @param frame Geometry in run units. Retains the RHF energy in Frame units.
    /// @return CAS energies, effective Hamiltonian and corrected totals [Hartree].
    QDNEVPT2Result calc_energy(Frame& frame);

  private:
    CASSCF<Method> reference_;
};

/// @brief CCSD on RHF or all-electron UHF (energy only).
///
/// The amplitude iteration is `cpu::Driver<cc::Phase>` (`update → mix →
/// energy → check`), the same preset shape as `cpu::md::MD`: stages are
/// mounted with `on(phase).add` in the constructor, the residual is
/// published on `ConvergenceMetrics`, and `AmplitudeConverged` decides.
/// This type does not assign convergence.
///
/// Molecular all-electron UHF with `RI::JK` uses the same auxiliary basis and
/// fitted Coulomb and exchange integrals for the reference and ground-state
/// correlation. UHF with `RI::None` uses exact integrals. Coulomb-only fitting
/// is unsupported for UCCSD. Spin-flip EOM requires exact integrals.
///
/// `ccsd_t` adds the (T) correction. EOM entries stay methods of this object.
///
/// `set_convergence`, `set_max_iter` and `set_diis` control the iteration.
/// `calc_energy(Frame&)` drives the reference SCF, then overwrites `kEnergy` with
/// the correlated total [eV]. Hartree stays on `CCSDResult`.
/// @tparam Method Concrete mean-field type (`RHF`, …). The reference is not
///         owned and must outlive `*this`.
template <typename Method>
class CCSD : public cpu::Driver<ATV::cc::Phase>, public internal::AmplitudeIteration
{
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Bind a mean-field reference.
    /// @param mf Mean-field method (not copied).
    explicit CCSD(Method& mf);

    /// @brief Drop the amplitude plan while its stage storage is alive.
    ~CCSD() override;

    CCSD(const CCSD&) = delete;
    CCSD& operator=(const CCSD&) = delete;
    CCSD(CCSD&&) = delete;
    CCSD& operator=(CCSD&&) = delete;

    /// @brief Exclude the lowest occupied orbitals from the correlation.
    /// @param frozen Spatial orbitals (>= 0, default 0). Forces and EOM need 0.
    void set_frozen(int frozen)
        requires(!std::is_same_v<Method, UHF>)
    {
        internal::check_frozen("CCSD", frozen);
        frozen_ = frozen;
        clear_pno();
    }

    /// @brief Select fixed MP2 pair domains for molecular RHF energies.
    /// @param threshold Dimensionless occupation cutoff, zero for all virtuals or nullopt for canonical CCSD.
    void set_pno_threshold(std::optional<double> threshold)
        requires std::is_same_v<Method, RHF>
    {
        if (threshold && (!std::isfinite(*threshold) || *threshold < 0))
            throw std::invalid_argument("CCSD: PNO threshold must be finite and nonnegative");
        pno_threshold_ = threshold;
        clear_pno();
    }
    /// @brief Selected pair occupation cutoff, absent for canonical CCSD.
    [[nodiscard]] std::optional<double> pno_threshold() const { return pno_threshold_; }
    /// @brief Retained virtual counts in lower triangular order over active occupied orbitals.
    [[nodiscard]] const std::vector<int>& pno_ranks() const { return pno_ranks_; }
    /// @brief Initial max absolute singles and projected doubles residuals [Ha], absent before a PNO solve.
    [[nodiscard]] std::optional<std::array<double, 2>> pno_first_residual() const { return pno_first_; }
    /// @brief Same maxima at the returned amplitudes [Ha].
    [[nodiscard]] std::optional<std::array<double, 2>> pno_residual() const { return pno_final_; }

    /// @brief Set the amplitude tolerance and invalidate pair diagnostics.
    /// @param tol Positive dimensionless increment bound.
    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): CCSD also invalidates the pair diagnostics
    void set_convergence(double tol)
    {
        AmplitudeIteration::set_convergence(tol);
        clear_pno();
    }
    /// @brief Change the iteration budget and invalidate pair diagnostics.
    /// @param cap Positive iteration count.
    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): CCSD also invalidates the pair diagnostics
    void set_max_iter(int cap)
    {
        AmplitudeIteration::set_max_iter(cap);
        clear_pno();
    }
    /// @brief Change DIIS storage and invalidate pair diagnostics.
    /// @param history Number of vectors, zero for Jacobi.
    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): CCSD also invalidates the pair diagnostics
    void set_diis(int history)
    {
        AmplitudeIteration::set_diis(history);
        clear_pno();
    }
    /// @brief Frozen occupied spatial orbitals (always 0 on UHF).
    [[nodiscard]] int frozen() const { return frozen_; }

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }

    /// @brief Nuclear forces are `calc_forces(Frame&)`.
    bool provides_force() const override { return !pno_threshold_ && !std::is_same_v<Method, UHF>; }

    /// @brief Unmixed update at the returned UHF amplitudes.
    /// @return Packed Euclidean norm [dimensionless].
    double residual_l2() const
        requires std::is_same_v<Method, UHF>
    {
        return l2_;
    }
    /// @brief Largest absolute update at the returned UHF amplitudes.
    /// @return Maximum absolute increment [dimensionless].
    double residual_max() const
        requires std::is_same_v<Method, UHF>
    {
        return maximum_;
    }

    /// @brief Whole-molecule evaluator.
    bool requires_full_frame() const override { return true; }

    /// @brief Nested budget is the amplitude iteration cap.
    /// @return `max_iter()` [dimensionless].
    BigInt default_budget() const override { return max_iter(); }

    /// @brief Amplitude stages do not assemble nuclear forces.
    /// @return False. `run_nested_erased` writes forces when the parent asks.
    bool phase_wants_forces(ATV::cc::Phase /*unused*/) const override { return false; }

    /// @brief Fresh SCF on the reference, then the amplitude solve.
    /// @param frame Geometry [Å]. Overwrites `kEnergy` with E_HF + E_corr [eV].
    /// @return Correlation and total energy [Hartree].
    CCSDResult calc_energy(Frame& frame);

    /// @brief Solve both sides of restricted CCSD at fixed RHF orbitals.
    /// @param frame Molecular geometry in run units. Receives the total energy on success.
    /// @return Spin-summed AO densities (including frozen orbitals), energies [Ha] and increment norms.
    /// @throws std::invalid_argument for unsupported references or a failed solve.
    CCSDDensityResult calc_density(Frame& frame)
        requires std::is_same_v<Method, RHF>;

    /// @brief Same solve, without writing `frame`.
    /// @param frame Geometry [Å], read only.
    /// @return Correlation and total energy [Hartree].
    CCSDResult calc_energy(const Frame& frame);

    /// @brief Run fresh RHF, configured spatial CCSD and canonical triples.
    /// @param frame Geometry [Å]. Receives the corrected total in run units.
    /// @return CCSD(T) energy components [Hartree]. The cached CCSD result
    ///         excludes triples. At least one occupied orbital must remain.
    CCSDTResult ccsd_t(Frame& frame);

    /// @brief Nuclear forces by central differences of CCSD over 1e-4 Bohr
    ///        or analytic CCSD(T) response on canonical Cartesian molecular RHF.
    ///
    /// Every displaced energy has the basis, the charge and the settings of
    /// the reference and of this object. The SCF tolerance is at most 1e-12 Ha
    /// and the amplitude tolerance at most 1e-10 there, and the iteration caps
    /// at least 200 and 100, because the difference divides the energy error by
    /// the step.
    /// @param frame Geometry; forces written to fx/fy/fz, energy to meta [eV].
    /// @param triples Include the perturbative triples correction in both energy and forces.
    /// @return Forces [eV/Å] and total energy [eV].
    /// @throws std::invalid_argument for anything but RHF, for density
    ///         fitting, frozen orbitals, point charges, a continuum solvent, a
    ///         MOM reference, and Car–Parrinello or XL-BOMD propagation.
    GradientResult calc_forces(Frame& frame, bool triples = false);

    /// @brief Vertical singlets from fresh molecular all-electron RHF and CCSD with exact integrals.
    /// @param frame Geometry in run units. Receives the neutral CCSD total on success.
    /// @param n_states Lowest real roots, 1 through p + p(p+1)/2 for p occupied–virtual pairs.
    /// @return Excitations [eV] with multiplicity, right residuals and ground-state energies [Hartree].
    /// @throws std::invalid_argument for an unsupported reference, empty space,
    ///         invalid count, or unconverged SCF or CCSD.
    /// @throws std::runtime_error if the requested real roots cannot be converged to 1e-9 Ha.
    EOMEECCSDResult eom_ee_ccsd(Frame& frame, int n_states = 1);

    /// @brief All-electron EOM-IP with RHF spatial or UHF spin multiplicities.
    /// @param frame Geometry in run units, receives the parent CCSD total (including charged parents).
    /// @param n_states Lowest real roots in the 1h and 2h1p space, counting both removal spins for UHF.
    /// @return E(N−1) − E(N) [eV], parent energies and right residuals [Ha].
    EOMIPCCSDResult eom_ip_ccsd(Frame& frame, int n_states = 1);

    /// @brief All-electron restricted CVS-IP with spatial multiplicities.
    /// @param frame Geometry in run units, receives the CCSD total.
    /// @param n_core Number of lowest occupied MOs defining core holes.
    /// @param n_states Number of lowest real roots.
    /// @return Ionization energies [eV] and right residuals [Ha].
    EOMIPCCSDResult cvs_eom_ip_ccsd(Frame& frame, int n_core, int n_states = 1)
        requires std::is_same_v<Method, RHF>;

    /// @brief Vertical electron attachment with all-electron molecular RHF or UHF and exact integrals.
    /// @param frame Geometry in run units. Receives the parent CCSD total only on success.
    /// @param n_states Positive number of lowest real roots. RHF counts spatial multiplicities.
    ///        UHF counts both spin channels in the 1p and 2p1h space, retaining ties.
    /// @return Signed E(N+1) − E(N) [eV], parent energies and normalized right residuals [Ha].
    EOMEACCSDResult eom_ea_ccsd(Frame& frame, int n_states = 1);

    /// @brief EOM-SF-CCSD spin-flip excitations. Not a member of `UHF`.
    /// @param frame Geometry [Å]. Drives a fresh UHF, then UCCSD, then SF-EOM.
    /// @param n_states Number of lowest SF roots (≥ 1).
    /// @param guess Optional density guess for the reference UHF.
    /// @return SF excitation energies [eV] plus UCCSD energetics [Hartree].
    /// @throws std::invalid_argument on a restricted reference, a
    ///         non-converged SCF or UCCSD, or an empty SF manifold.
    EOMSFCCSDResult eom_sf_ccsd(Frame& frame, int n_states = 1, const SCFInitialGuess* guess = nullptr);

    /// @brief One CCSD on the parent's Runtime.
    ///
    /// Energy is accumulated onto `kEnergy` [eV]. When the parent requests
    /// forces, `kAtom_f*` is accumulated too [eV/Å].
    /// @param ctx Parent context. Loop status is restored on exit.
    /// @param frame Parent frame.
    /// @param budget Amplitude iterations; `<= 0` uses `max_iter`.
    /// @return Iterations the amplitude driver walked.
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget) override;

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    enum class Write
    {
        None,
        Overwrite,
        Accumulate
    };
    template <class Result>
    Result charged(Frame& frame, int n_states, std::optional<int> core);
    struct Loop;
    struct PriorEnergy
    {
        bool energy = false;
        double energy_v = 0.0;
        bool electronic = false;
        double electronic_v = 0.0;
    };

    /// @brief SCF total that was on the frame before the reference `calc_energy`.
    static PriorEnergy capture(const Frame& frame);
    /// @brief Write the correlated total [eV] over or onto the saved value.
    static void store_energy(Frame& frame, double e_ev, Write write, const PriorEnergy& prior);

    /// @brief Amplitude driver. A null `nested` walks this object's Runtime;
    ///        otherwise `Driver::run_nested` on the parent. The caller has
    ///        already converged the reference SCF.
    CCSDResult solve_amplitudes(Frame& frame, Write write, const PriorEnergy& prior, int cap, cpu::Context* nested);
    /// @brief Run the open cycle on this driver's runtime.
    CCSDResult walk_amplitudes(Frame& frame, Write write, const PriorEnergy& prior, int cap, double* packed = nullptr);
    /// @brief Read the cycle the criterion accepted and write energy if asked.
    CCSDResult finish(Frame& frame, int executed, int cap, Write write, const PriorEnergy& prior);
    GradientResult triples_gradient_(Frame& frame, const PriorEnergy& prior)
        requires std::is_same_v<Method, RHF>;

    /// @brief Reference SCF and correlated forces.
    GradientResult compute_forces(Frame& frame, Write write, cpu::Context* nested, bool triples = false);
    /// @brief Energy derivatives over the nuclear coordinates by central differences.
    /// @param frame Geometry [Å].
    /// @return dE/dR [Hartree/Bohr], one row per atom.
    [[nodiscard]] xt::xtensor<double, 2> differentiate_(const Frame& frame) const
        requires std::is_same_v<Method, RHF>;

    void clear_pno()
    {
        pno_ranks_.clear();
        pno_first_.reset();
        pno_final_.reset();
    }
    void prepare_reference();
    std::optional<double> pno_threshold_;
    std::vector<int> pno_ranks_;
    std::optional<std::array<double, 2>> pno_first_, pno_final_;
    Method* mf_ = nullptr;
    int frozen_ = 0;
    std::unique_ptr<Loop> loop_;
    double l2_ = 0, maximum_ = 0;
    CCSDResult last_{};
    int executed_ = 0;
};

/// @brief Closed-shell CC2.
///
/// The amplitude iteration is `cpu::Driver<cc::Phase>` (`update → mix →
/// energy → check`), the same preset shape as `cpu::md::MD` and
/// `cpu::scf::CCSD`: stages are mounted with `on(phase).add` in the
/// constructor, the residual is published on `ConvergenceMetrics`, and
/// `AmplitudeConverged` decides. This type does not assign convergence.
///
/// The optimized `ccsd.update_amps` raises on `cc2` and is not this residual.
/// `eom_cc2` stays a method of this object.
///
/// `set_convergence`, `set_max_iter` and `set_diis` control the iteration.
/// `calc_energy(Frame&)` drives the reference SCF, then overwrites `kEnergy` with
/// the correlated total [eV]. Hartree stays on `CC2Result`. There is no
/// `forces` entry.
/// @tparam Method Concrete mean-field type (`RHF`, …). The reference is not
///         owned and must outlive `*this`.
template <typename Method>
class CC2 : public cpu::Driver<ATV::cc::Phase>, public internal::AmplitudeIteration
{
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Bind a mean-field reference.
    /// @param mf Mean-field method (not copied).
    explicit CC2(Method& mf);

    /// @brief Drop the amplitude plan while its stage storage is alive.
    ~CC2() override;

    CC2(const CC2&) = delete;
    CC2& operator=(const CC2&) = delete;
    CC2(CC2&&) = delete;
    CC2& operator=(CC2&&) = delete;

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }

    /// @brief Nuclear forces are not implemented.
    bool provides_force() const override { return false; }

    /// @brief Whole-molecule evaluator.
    bool requires_full_frame() const override { return true; }

    /// @brief Nested budget is the amplitude iteration cap.
    /// @return `max_iter()` [dimensionless].
    BigInt default_budget() const override { return max_iter(); }

    /// @brief Amplitude stages do not assemble nuclear forces.
    /// @return False.
    bool phase_wants_forces(ATV::cc::Phase /*unused*/) const override { return false; }

    /// @brief Fresh SCF on the reference, then the amplitude solve.
    /// @param frame Geometry [Å]. Overwrites `kEnergy` with E_HF + E_corr [eV].
    /// @return Correlation and total energy [Hartree].
    CC2Result calc_energy(Frame& frame);

    /// @brief Same solve, without writing `frame`.
    /// @param frame Geometry [Å], read only.
    /// @return Correlation and total energy [Hartree].
    CC2Result calc_energy(const Frame& frame);

    /// @brief Singlet EOM-CC2. Not a member of `RHF`.
    /// @param frame Geometry [Å]. Drives a fresh SCF, then CC2, then EOM.
    /// @param n_states Number of lowest singlet roots (≥ 1).
    /// @return Singlet ω [eV] plus CC2 energetics [Hartree].
    /// @throws std::invalid_argument on a non-restricted reference, a
    ///         non-converged SCF or CC2, or n_states out of range.
    EOMCC2Result eom_cc2(Frame& frame, int n_states = 1);

    /// @brief One CC2 on the parent's Runtime.
    ///
    /// Energy is accumulated onto `kEnergy` [eV]. A force request throws:
    /// this method has no nuclear forces.
    /// @param ctx Parent context. Loop status is restored on exit.
    /// @param frame Parent frame.
    /// @param budget Amplitude iterations; `<= 0` uses `max_iter`.
    /// @return Iterations the amplitude driver walked.
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget) override;

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    enum class Write
    {
        None,
        Overwrite,
        Accumulate
    };
    struct Loop;
    struct PriorEnergy
    {
        bool energy = false;
        double energy_v = 0.0;
        bool electronic = false;
        double electronic_v = 0.0;
    };

    /// @brief SCF total that was on the frame before the reference `calc_energy`.
    static PriorEnergy capture(const Frame& frame);
    /// @brief Write the correlated total [eV] over or onto the saved value.
    static void store_energy(Frame& frame, double e_ev, Write write, const PriorEnergy& prior);

    /// @brief Closed-shell RHF only. `what` names the throwing entry.
    void require_reference(const char* what) const;

    /// @brief Reference SCF, then the amplitude driver. A null `nested`
    ///        walks this object's Runtime; otherwise `Driver::run_nested`
    ///        on the parent.
    CC2Result solve(Frame& frame, Write write, int cap, cpu::Context* nested);
    /// @brief Run the open cycle on this driver's runtime.
    CC2Result walk_amplitudes(Frame& frame, Write write, const PriorEnergy& prior, int cap);
    /// @brief Read the cycle the criterion accepted and write energy if asked.
    CC2Result finish(Frame& frame, int executed, int cap, Write write, const PriorEnergy& prior);

    Method* mf_ = nullptr;
    std::unique_ptr<Loop> loop_;
    CC2Result last_{};
    int executed_ = 0;
};

} // namespace ATV::cpu::scf
