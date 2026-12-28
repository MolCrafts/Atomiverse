/// @file cpu/scf/post_hf.h
/// @brief Post-HF correlation types. They are not methods of `MeanFieldMethod`.
///
/// Boundary transplanted from PySCF (not re-derived):
/// - `pyscf.mp.mp2.MP2(mf)` / `kernel` — correlation on a mean-field reference
/// - `pyscf.cc.ccsd.CCSD` / `ccsd_t` — CCSD and the (T) correction live on the
///   CC object, not on the SCF class. CC2 is `pyscf.cc.rccsd.RCCSD` with
///   `cc2=True` (`update_amps` / `energy` / `kernel`). Both amplitude
///   iterations are `Driver<cc::Phase>`. `eomee_ccsd_singlet`, `ipccsd`,
///   `eaccsd`, and `eomsf_ccsd` are methods of the CC object — not of
///   `RHF` / `UHF`. EOM-CC2 is `CC2::eom_cc2`.
/// - `pyscf.mcscf.CASCI` / `CASSCF(mf, ncas, nelecas)` (`mc1step.kernel`)
///   and `mrpt.NEVPT(mc)`. CASSCF's macro iteration is `Driver<mc::Phase>`.
///
/// Each type holds a reference to a concrete mean-field method (`RHF`, `UHF`,
/// `ROHF`, `RKS`, …) and drives `run` itself. `MeanFieldMethod` keeps SCF
/// `run` / `forces` only.
#pragma once
#include <optional>

#include <memory>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/casci.h"
#include "atomiverse/cpu/scf/casscf.h"
#include "atomiverse/cpu/scf/cc2.h"
#include "atomiverse/cpu/scf/ccsd.h"
#include "atomiverse/cpu/scf/eom_cc2.h"
#include "atomiverse/cpu/scf/eom_ea_ccsd.h"
#include "atomiverse/cpu/scf/eom_ee_ccsd.h"
#include "atomiverse/cpu/scf/eom_ip_ccsd.h"
#include "atomiverse/cpu/scf/eom_sf_ccsd.h"
#include "atomiverse/cpu/scf/fci.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/scf/mp2.h"
#include "atomiverse/cpu/scf/mp3.h"
#include "atomiverse/cpu/scf/mp4.h"
#include "atomiverse/cpu/scf/nevpt2.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include <type_traits>

namespace ATV {
namespace cpu {
namespace scf {
class RHF;
class UHF;

/// @brief Canonical MP2 on a mean-field reference.
///
/// Mirrors `pyscf.mp.mp2.MP2(mf)`: `frozen` and the Grimme OS/SS scales are
/// parameters of this object (`kernel` → `run`). Closed-shell `RHF`/`RKS` →
/// RMP2 or RI-MP2; `UHF` → UMP2; `ROHF` → ROMP2. `forces` is the nuclear
/// gradient of E_HF + E_corr (PySCF `nuc_grad_method().kernel()`).
/// @tparam Method Concrete mean-field type (`RHF`, `UHF`, `ROHF`, `RKS`, …).
template <typename Method>
class MP2 {
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method (not copied).
    explicit MP2(Method& mf);

    /// @brief Lowest occupied spatial MOs excluded from the correlation sum.
    ///        PySCF `MP2(mf, frozen=N)`. 0 = correlate every occupied MO.
    int frozen = 0;

    /// @brief Opposite-spin scale (dimensionless). 1 = plain MP2; SCS = 1.2;
    ///        SOS = 1.3; B2PLYP = `xc::hybrid_pt2_fraction`.
    double os_scale = 1.0;

    /// @brief Same-spin scale (dimensionless). 1 = plain MP2; SCS = 1/3;
    ///        SOS = 0; B2PLYP = `xc::hybrid_pt2_fraction`.
    double ss_scale = 1.0;

    /// @brief Fresh SCF on `mf`, then MP2; writes correlated Frame energy [eV].
    ///        The bound mean-field method retains its reference energy [Hartree].
    /// @param frame Geometry [Å]; kEnergy overwritten with MP2 total [eV].
    /// @param guess Optional density guess for the reference SCF.
    /// @return Correlation and total energy [Hartree].
    MP2Result run(Frame& frame, const SCFInitialGuess* guess = nullptr);

    /// @brief Analytic nuclear forces on E_HF + E_corr [eV/Å].
    /// @param frame Geometry; forces written to fx/fy/fz, energy to meta.
    /// @param guess Optional density guess for the reference SCF.
    /// @return Forces [eV/Å] and total MP2 energy [eV].
    GradientResult forces(Frame& frame, const SCFInitialGuess* guess = nullptr);

  private:
    template <typename>
    friend class Hessian;
    Method* mf_ = nullptr;
};

/// @brief Closed-shell MP3. Mirrors a post-HF object on an RHF reference
///        (PySCF 2.x has no `mp.MP3`; the energy kernel is unchanged).
template <typename Method>
class MP3 {
  public:
    explicit MP3(Method& mf);
    /// @brief Frozen occupied spatial MOs (0 = full). Same convention as `MP2`.
    int frozen = 0;
    /// @param frame Geometry [Å].
    /// @param guess Optional density guess for the reference SCF.
    /// @return MP3 correlation pieces [Hartree].
    MP3Result run(Frame& frame, const SCFInitialGuess* guess = nullptr);

  private:
    Method* mf_ = nullptr;
};

/// @brief Closed-shell MP4(SDTQ) on an RHF reference.
template <typename Method>
class MP4 {
  public:
    explicit MP4(Method& mf);
    /// @brief Frozen occupied spatial MOs (0 = full).
    int frozen = 0;
    /// @param frame Geometry [Å].
    /// @param guess Optional density guess for the reference SCF.
    /// @return MP4 correlation pieces [Hartree].
    MP4Result run(Frame& frame, const SCFInitialGuess* guess = nullptr);

  private:
    Method* mf_ = nullptr;
};

/// @brief Tiny full CI on an RHF reference (`pyscf.fci.FCI(mf)` shape).
template <typename Method>
class FCI {
  public:
    explicit FCI(Method& mf);
    /// @param frame Geometry [Å]. Drives a fresh SCF, then the CI.
    /// @return Full-CI total and correlation energy [Hartree].
    FCIResult run(Frame& frame);

  private:
    Method* mf_ = nullptr;
};

/// @brief Closed-shell CASCI. Mirrors `pyscf.mcscf.CASCI(mf, ncas, nelecas)`.
template <typename Method>
class CASCI {
  public:
    /// @brief Borrow a closed-shell RHF reference.
    /// @param mf Reference that must outlive this calculation.
    explicit CASCI(Method& mf);
    /// @brief Converge RHF and diagonalize at fixed orbitals.
    /// @param frame Geometry [Å]. Energy remains the RHF total in Frame units.
    /// @param ncas Active spatial orbitals.
    /// @param nelecas Active electrons (even, closed-shell).
    /// @return CASCI active, total and correlation energies [Hartree].
    CASCIResult run(Frame& frame, int ncas, int nelecas);

  private:
    Method* mf_ = nullptr;
};

/// @brief Closed-shell CASSCF. Mirrors `pyscf.mcscf.CASSCF(mf, ncas, nelecas)`.
///
/// The orbital macro-iteration is `cpu::Driver<mc::Phase>` (`rotate →
/// casci → gradient → check`). The constructor mounts the stages with
/// `on(phase).add`. `OrbitalGradientConverged` requires
/// `ConvergenceMetrics::residual` to be below `orb_tol`. Ordinary CASSCF
/// publishes max |g_pq|, where g_pq = 2(F_pq - F_qp). Weighted CASSCF
/// publishes the Euclidean norm of the packed antisymmetric generalized
/// Fock matrix F - F^T, counting each nonredundant orbital pair once.
///
/// PySCF 2.14.0: `pyscf/mcscf/__init__.py` `CASSCF` and
/// `pyscf/mcscf/mc1step.py` `kernel` / `casci` / `gen_g_hop` / `rotate_mo`.
/// Orbital rotations use inverse BFGS with a local symmetric rank-one
/// update for resolved negative curvature.
///
/// Parameters are constructor arguments, fixed after construction.
/// `run(Frame&)` drives the reference SCF, then overwrites `kEnergy`
/// with the correlated total [eV]. Hartree stays on `CASSCFResult`.
/// Standalone forces require a stationary single root.
/// @tparam Method Concrete mean-field type (`RHF`, …). The reference is
///         not owned and must outlive `*this`.
template <typename Method>
class CASSCF : public cpu::Driver<ATV::mc::Phase> {
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Bind a mean-field reference. `orb_tol` is
    ///        `max(mf.tol, 1e-8)` [Hartree] and the macro cap is 50.
    /// @param mf Mean-field method (not copied).
    /// @param ncas_in Active spatial orbitals.
    /// @param nelecas_in Active electrons (even, closed-shell).
    explicit CASSCF(Method& mf, int ncas_in, int nelecas_in);

    /// @brief Bind a mean-field reference with an explicit gradient
    ///        tolerance and macro-iteration cap.
    /// @param mf Mean-field method (not copied).
    /// @param ncas_in Active spatial orbitals.
    /// @param nelecas_in Active electrons (even, closed-shell).
    /// @param orb_tol_in max |g_pq| tolerance [Hartree].
    /// @param max_macro_in Macro-iteration cap [dimensionless].
    CASSCF(Method& mf, int ncas_in, int nelecas_in, double orb_tol_in,
           int max_macro_in);

    /// @brief Optimize common orbitals for the lowest Ms=0 roots.
    /// @param mf Borrowed closed-shell RHF reference.
    /// @param ncas_in Active spatial orbitals.
    /// @param nelecas_in Even number of active electrons.
    /// @param weights Nonnegative root weights summing to one (dimensionless).
    /// @param orb_tol_in Tolerance on the Euclidean norm of the packed
    ///        antisymmetric generalized Fock matrix [Hartree].
    /// @param max_macro_in Maximum orbital iterations.
    CASSCF(Method& mf, int ncas_in, int nelecas_in, std::vector<double> weights,
           double orb_tol_in = 1e-8, int max_macro_in = 500);

    /// @brief Drop the orbital plan while its stage storage is alive.
    ~CASSCF() override;

    CASSCF(const CASSCF&) = delete;
    CASSCF& operator=(const CASSCF&) = delete;
    CASSCF(CASSCF&&) = delete;
    CASSCF& operator=(CASSCF&&) = delete;

    /// @brief Active spatial orbitals. Fixed at construction.
    const int ncas;
    /// @brief Active electrons (even, closed-shell). Fixed at construction.
    const int nelecas;
    /// @brief Residual tolerance [Hartree] for max |g_pq| in ordinary CASSCF
    ///        or the Euclidean norm of the packed antisymmetric generalized
    ///        Fock matrix in weighted CASSCF.
    const double orb_tol;
    /// @brief Macro-iteration cap [dimensionless].
    const int max_macro;

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }

    /// @brief Nested force evaluations are unsupported.
    bool provides_force() const override { return false; }

    /// @brief Whole-molecule evaluator.
    bool requires_full_frame() const override { return true; }

    /// @brief Nested budget is the macro-iteration cap.
    /// @return `max_macro` [dimensionless].
    int default_budget() const override { return max_macro; }

    /// @brief Orbital stages do not assemble nuclear forces.
    /// @return False.
    bool phase_wants_forces(ATV::mc::Phase) const override { return false; }

    /// @brief Fresh SCF on the reference, then the orbital macro-iteration.
    /// @param frame Geometry [Å]. Overwrites `kEnergy` with E_CASSCF [eV].
    /// @return Total and correlation energy [Hartree].
    /// @throws std::invalid_argument if the reference is not closed-shell
    ///         RHF, the SCF did not converge, or the orbital gradient did
    ///         not fall under `orb_tol`.
    CASSCFResult run(Frame& frame);

    /// @brief Same solve, without writing `frame`.
    /// @param frame Geometry [Å], read only.
    /// @return Total and correlation energy [Hartree].
    CASSCFResult run(const Frame& frame);
    /// @brief Analytic single-root forces for Cartesian RHF orbitals.
    /// @param frame Molecular geometry in run units. Receives energy and forces.
    /// @return Total energy [eV] and forces [eV/Å].
    GradientResult forces(Frame& frame);

    /// @brief One CASSCF on the parent's Runtime.
    ///
    /// Energy is accumulated onto `kEnergy` [eV]. A parent that requests
    /// forces is refused: only standalone gradients are supported.
    /// @param ctx Parent context. Loop status is restored on exit.
    /// @param frame Parent frame.
    /// @param budget Macro iterations; `<= 0` uses `max_macro`.
    /// @return Iterations the orbital driver walked.
    int run_nested_erased(cpu::Context& ctx, cpu::Frame& frame,
                          int budget) override;

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    template <typename>
    friend class NEVPT2;
    enum class Write { None, Overwrite, Accumulate };
    struct Loop;
    struct PriorEnergy {
        bool energy = false;
        double energy_v = 0.0;
        bool electronic = false;
        double electronic_v = 0.0;
    };

    /// @brief SCF total that was on the frame before the reference `run`.
    static PriorEnergy capture(const Frame& frame);
    /// @brief Write the correlated total [eV] over or onto the saved value.
    static void store_energy(Frame& frame, double e_ev, Write write,
                             const PriorEnergy& prior);

    /// @brief Closed-shell RHF only. `what` names the throwing entry.
    void require_reference(const char* what) const;

    /// @brief Reference SCF, then the orbital driver. A null `nested`
    ///        walks this object's Runtime; otherwise `Driver::run_nested`
    ///        on the parent.
    CASSCFResult solve(Frame& frame, Write write, int cap, cpu::Context* nested,
                       GradientResult* gradient = nullptr);
    /// @brief Drive an open orbital cycle while its caller retains the state.
    CASSCFResult iterate(Frame& frame, Write write, int cap,
                         cpu::Context* nested, const PriorEnergy& prior);
    /// @brief Read the cycle the criterion accepted and write energy if asked.
    CASSCFResult finish(Frame& frame, int executed, int cap, Write write,
                        const PriorEnergy& prior);

    Method* mf_ = nullptr;
    std::vector<double> weights_;
    std::unique_ptr<Loop> loop_;
    int executed_ = 0;
};

/// @brief Strongly contracted NEVPT2 on a state-specific closed-shell CASSCF reference.
template <typename Method>
class NEVPT2 {
  public:
    /// @brief Borrow the mean-field method for subsequent runs.
    /// @param mf Closed-shell RHF instance that outlives this object.
    explicit NEVPT2(Method& mf);
    /// @brief Solve RHF and CASSCF, then contract the eight external classes.
    /// @param frame Geometry [Å]. Retains the RHF energy in Frame units.
    /// @param ncas Active spatial orbitals.
    /// @param nelecas Active electrons (even, closed-shell).
    /// @return NEVPT2 total and PT2 correlation [Hartree].
    NEVPT2Result run(Frame& frame, int ncas, int nelecas);

  private:
    Method* mf_ = nullptr;
};

/// @brief CCSD on RHF or all-electron UHF (energy only).
///
/// The amplitude iteration is `cpu::Driver<cc::Phase>` (`update → mix →
/// energy → check`), the same preset shape as `cpu::md::MD`: stages are
/// mounted with `on(phase).add` in the constructor, the residual is
/// published on `ConvergenceMetrics`, and `AmplitudeConverged` decides.
/// This type does not assign convergence.
///
/// PySCF 2.14.0: `pyscf/cc/ccsd.py` `kernel` / `CCSD.run_diis` / `energy`,
/// and `pyscf/cc/rccsd.py` `update_amps` / `energy` (the spatial residual).
/// `ccsd_t` is `CCSD.ccsd_t`. EOM entries stay methods of this object.
///
/// Parameters are constructor arguments, fixed after construction.
/// `run(Frame&)` drives the reference SCF, then overwrites `kEnergy` with
/// the correlated total [eV]. Hartree stays on `CCSDResult`.
/// @tparam Method Concrete mean-field type (`RHF`, …). The reference is not
///         owned and must outlive `*this`.
template <typename Method>
class CCSD : public cpu::Driver<ATV::cc::Phase> {
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Bind a mean-field reference.
    /// @param mf Mean-field method (not copied).
    /// @param diis_in Amplitude DIIS. False = Jacobi, same fixed point.
    /// @param frozen_in Frozen core count. UHF and RHF gradients require
    ///        zero. RHF energies exclude the lowest frozen occupied MOs.
    /// @param tol_in Dimensionless amplitude tolerance, max|Δt| on RHF
    ///        and packed L2 on UHF. UHF also requires |ΔE| < 1e-12 Ha.
    /// @param max_iter_in Amplitude iteration cap [dimensionless].
    explicit CCSD(Method& mf, bool diis_in = true, int frozen_in = 0,
                  double tol_in = 1e-10, int max_iter_in = 100);

    /// @brief Drop the amplitude plan while its stage storage is alive.
    ~CCSD() override;

    CCSD(const CCSD&) = delete;
    CCSD& operator=(const CCSD&) = delete;
    CCSD(CCSD&&) = delete;
    CCSD& operator=(CCSD&&) = delete;

    /// @brief Amplitude DIIS. Fixed at construction.
    const bool diis;
    /// @brief Frozen occupied count (0 = correlate every occupied MO).
    const int frozen;
    /// @brief Amplitude tolerance [dimensionless].
    const double tol;
    /// @brief Amplitude iteration cap [dimensionless].
    const int max_iter;

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }

    /// @brief Nuclear forces are `forces(Frame&)`.
    bool provides_force() const override {
        return !std::is_same_v<Method, UHF>;
    }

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
    /// @return `max_iter` [dimensionless].
    int default_budget() const override { return max_iter; }

    /// @brief Amplitude stages do not assemble nuclear forces.
    /// @return False. `run_nested_erased` writes forces when the parent asks.
    bool phase_wants_forces(ATV::cc::Phase) const override { return false; }

    /// @brief Fresh SCF on the reference, then the amplitude solve.
    /// @param frame Geometry [Å]. Overwrites `kEnergy` with E_HF + E_corr [eV].
    /// @return Correlation and total energy [Hartree].
    CCSDResult run(Frame& frame);

    /// @brief Same solve, without writing `frame`.
    /// @param frame Geometry [Å], read only.
    /// @return Correlation and total energy [Hartree].
    CCSDResult run(const Frame& frame);

    /// @brief Run fresh RHF, configured spatial CCSD and canonical triples.
    /// @param frame Geometry [Å]. Receives the corrected total in run units.
    /// @return CCSD(T) energy components [Hartree]. The cached CCSD result
    ///         excludes triples. At least one occupied orbital must remain.
    CCSDTResult ccsd_t(Frame& frame);

    /// @brief Nuclear forces on E_HF + E_CCSD [eV/Å].
    /// @param frame Geometry; forces written to fx/fy/fz, energy to meta [eV].
    /// @return Forces [eV/Å] and total CCSD energy [eV].
    GradientResult forces(Frame& frame);

    /// @brief Singlet EOM-EE-CCSD. Mirrors
    ///        `pyscf.cc.ccsd.CCSD.eomee_ccsd_singlet` (which builds
    ///        `eom_rccsd.EOMEESinglet(cc)`). Not a member of `RHF`.
    /// @param frame Geometry [Å]. Drives a fresh SCF, then CCSD, then EOM.
    /// @param n_states Number of lowest singlet roots (≥ 1).
    /// @return Singlet ω [eV] plus CCSD energetics [Hartree].
    /// @throws std::invalid_argument on a non-restricted reference, missing
    ///         virtuals, a non-converged SCF or CCSD, or n_states out of range.
    EOMEECCSDResult eom_ee_ccsd(Frame& frame, int n_states = 1);

    /// @brief Restricted all-electron EOM-IP with spatial multiplicities.
    /// @param frame Geometry in run units, receives the neutral CCSD total.
    /// @param n_states Lowest real roots, from 1 through o + o²v for o occupied and v virtual orbitals.
    /// @return E(N−1) − E(N) [eV], neutral energies and right residuals [Ha].
    EOMIPCCSDResult eom_ip_ccsd(Frame& frame, int n_states = 1);

    /// @brief All-electron restricted CVS-IP with spatial multiplicities.
    /// @param frame Geometry in run units, receives the CCSD total.
    /// @param n_core Number of lowest occupied MOs defining core holes.
    /// @param n_states Number of lowest real roots.
    /// @return Ionization energies [eV] and right residuals [Ha].
    EOMIPCCSDResult cvs_eom_ip_ccsd(Frame& frame, int n_core, int n_states = 1)
        requires std::is_same_v<Method, RHF>;

    /// @brief Restricted all-electron EOM-EA with spatial multiplicities.
    /// @param frame Geometry in run units, receives the neutral CCSD total.
    /// @param n_states Lowest real roots, from 1 through v + ov² for o occupied and v virtual orbitals.
    /// @return E(N+1) − E(N) [eV], neutral energies and right residuals [Ha].
    EOMEACCSDResult eom_ea_ccsd(Frame& frame, int n_states = 1);

    /// @brief EOM-SF-CCSD spin-flip excitations. Mirrors
    ///        `pyscf.cc.uccsd.UCCSD.eomsf_ccsd`. Not a member of `UHF`.
    /// @param frame Geometry [Å]. Drives a fresh UHF, then UCCSD, then SF-EOM.
    /// @param n_states Number of lowest SF roots (≥ 1).
    /// @param guess Optional density guess for the reference UHF.
    /// @return SF excitation energies [eV] plus UCCSD energetics [Hartree].
    /// @throws std::invalid_argument on a restricted reference, a
    ///         non-converged SCF or UCCSD, or an empty SF manifold.
    EOMSFCCSDResult eom_sf_ccsd(Frame& frame, int n_states = 1,
                                const SCFInitialGuess* guess = nullptr);

    /// @brief One CCSD on the parent's Runtime.
    ///
    /// Energy is accumulated onto `kEnergy` [eV]. When the parent requests
    /// forces, `kAtom_f*` is accumulated too [eV/Å].
    /// @param ctx Parent context. Loop status is restored on exit.
    /// @param frame Parent frame.
    /// @param budget Amplitude iterations; `<= 0` uses `max_iter`.
    /// @return Iterations the amplitude driver walked.
    int run_nested_erased(cpu::Context& ctx, cpu::Frame& frame,
                          int budget) override;

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    enum class Write { None, Overwrite, Accumulate };
    template <class Result>
    Result charged(Frame& frame, int n_states, std::optional<int> core);
    struct Loop;
    struct PriorEnergy {
        bool energy = false;
        double energy_v = 0.0;
        bool electronic = false;
        double electronic_v = 0.0;
    };

    /// @brief SCF total that was on the frame before the reference `run`.
    static PriorEnergy capture(const Frame& frame);
    /// @brief Write the correlated total [eV] over or onto the saved value.
    static void store_energy(Frame& frame, double e_ev, Write write,
                             const PriorEnergy& prior);

    /// @brief Amplitude driver. A null `nested` walks this object's Runtime;
    ///        otherwise `Driver::run_nested` on the parent. The caller has
    ///        already converged the reference SCF.
    CCSDResult solve_amplitudes(Frame& frame, Write write,
                                const PriorEnergy& prior, int cap,
                                cpu::Context* nested);
    /// @brief Run the open cycle on this driver's runtime.
    CCSDResult walk_amplitudes(Frame& frame, Write write,
                               const PriorEnergy& prior, int cap);
    /// @brief Read the cycle the criterion accepted and write energy if asked.
    CCSDResult finish(Frame& frame, int executed, int cap, Write write,
                      const PriorEnergy& prior);
    /// @brief Reference SCF plus finite-difference forces.
    GradientResult compute_forces(Frame& frame, Write write,
                                  cpu::Context* nested);

    Method* mf_ = nullptr;
    std::unique_ptr<Loop> loop_;
    double l2_ = 0, maximum_ = 0;
    CCSDResult last_{};
    int executed_ = 0;
};

/// @brief Closed-shell CC2. Mirrors `pyscf.cc.rccsd.RCCSD` with `cc2=True`.
///
/// The amplitude iteration is `cpu::Driver<cc::Phase>` (`update → mix →
/// energy → check`), the same preset shape as `cpu::md::MD` and
/// `cpu::scf::CCSD`: stages are mounted with `on(phase).add` in the
/// constructor, the residual is published on `ConvergenceMetrics`, and
/// `AmplitudeConverged` decides. This type does not assign convergence.
///
/// PySCF 2.14.0: `pyscf/cc/ccsd.py` `kernel` (`update_amps`, `run_diis`,
/// `energy`; `RCCSD.kernel` calls `CCSDBase.ccsd`) and `pyscf/cc/rccsd.py`
/// `update_amps` when `cc.cc2`, plus `energy`. The optimized
/// `ccsd.update_amps` raises on `cc2` and is not this residual. `eom_cc2`
/// stays a method of this object.
///
/// Parameters are constructor arguments, fixed after construction.
/// `run(Frame&)` drives the reference SCF, then overwrites `kEnergy` with
/// the correlated total [eV]. Hartree stays on `CC2Result`. There is no
/// `forces` entry.
/// @tparam Method Concrete mean-field type (`RHF`, …). The reference is not
///         owned and must outlive `*this`.
template <typename Method>
class CC2 : public cpu::Driver<ATV::cc::Phase> {
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Bind a mean-field reference.
    /// @param mf Mean-field method (not copied).
    /// @param diis_in Amplitude DIIS. False = Jacobi, same fixed point.
    /// @param tol_in Amplitude residual tolerance, max|Δt| [dimensionless].
    /// @param max_iter_in Amplitude iteration cap [dimensionless].
    explicit CC2(Method& mf, bool diis_in = true, double tol_in = 1e-10,
                 int max_iter_in = 100);

    /// @brief Drop the amplitude plan while its stage storage is alive.
    ~CC2() override;

    CC2(const CC2&) = delete;
    CC2& operator=(const CC2&) = delete;
    CC2(CC2&&) = delete;
    CC2& operator=(CC2&&) = delete;

    /// @brief Amplitude DIIS. Fixed at construction.
    const bool diis;
    /// @brief max|Δt| tolerance [dimensionless].
    const double tol;
    /// @brief Amplitude iteration cap [dimensionless].
    const int max_iter;

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }

    /// @brief Nuclear forces are not implemented.
    bool provides_force() const override { return false; }

    /// @brief Whole-molecule evaluator.
    bool requires_full_frame() const override { return true; }

    /// @brief Nested budget is the amplitude iteration cap.
    /// @return `max_iter` [dimensionless].
    int default_budget() const override { return max_iter; }

    /// @brief Amplitude stages do not assemble nuclear forces.
    /// @return False.
    bool phase_wants_forces(ATV::cc::Phase) const override { return false; }

    /// @brief Fresh SCF on the reference, then the amplitude solve.
    /// @param frame Geometry [Å]. Overwrites `kEnergy` with E_HF + E_corr [eV].
    /// @return Correlation and total energy [Hartree].
    CC2Result run(Frame& frame);

    /// @brief Same solve, without writing `frame`.
    /// @param frame Geometry [Å], read only.
    /// @return Correlation and total energy [Hartree].
    CC2Result run(const Frame& frame);

    /// @brief Singlet EOM-CC2. Mirrors PySCF `cc.RCCSD` with `cc2=True`
    ///        followed by `eomee_ccsd_singlet`. Not a member of `RHF`.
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
    int run_nested_erased(cpu::Context& ctx, cpu::Frame& frame,
                          int budget) override;

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    enum class Write { None, Overwrite, Accumulate };
    struct Loop;
    struct PriorEnergy {
        bool energy = false;
        double energy_v = 0.0;
        bool electronic = false;
        double electronic_v = 0.0;
    };

    /// @brief SCF total that was on the frame before the reference `run`.
    static PriorEnergy capture(const Frame& frame);
    /// @brief Write the correlated total [eV] over or onto the saved value.
    static void store_energy(Frame& frame, double e_ev, Write write,
                             const PriorEnergy& prior);

    /// @brief Closed-shell RHF only. `what` names the throwing entry.
    void require_reference(const char* what) const;

    /// @brief Reference SCF, then the amplitude driver. A null `nested`
    ///        walks this object's Runtime; otherwise `Driver::run_nested`
    ///        on the parent.
    CC2Result solve(Frame& frame, Write write, int cap, cpu::Context* nested);
    /// @brief Read the cycle the criterion accepted and write energy if asked.
    CC2Result finish(Frame& frame, int executed, int cap, Write write,
                     const PriorEnergy& prior);

    Method* mf_ = nullptr;
    std::unique_ptr<Loop> loop_;
    CC2Result last_{};
    int executed_ = 0;
};

} // namespace scf
} // namespace cpu
} // namespace ATV
