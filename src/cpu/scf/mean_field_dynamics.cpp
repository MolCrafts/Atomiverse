/// @file src/cpu/scf/mean_field_dynamics.cpp
/// @brief `MeanFieldMethod<D>` as the force of a dynamics driver: nested launch, XL-BOMD, Car-Parrinello.

#include "atomiverse/cpu/scf/methods.h"
#include "mean_field_vv10.h"

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/electronic/aspc_predictor.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/linalg/density.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/scf/internal/gradient.h"
#include "atomiverse/cpu/scf/internal/hamiltonian_builder.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/mean_field_energy.h"
#include "atomiverse/cpu/scf/internal/pcm.h"

namespace ATV::cpu::scf
{

namespace
{

/// @brief Publish the two Car-Parrinello electronic energies [eV] on the frame
///        so Thermo, observers and `cpu::md::CpmdConserved` see the
///        adiabaticity signal (which `CpmdConserved` requires: it throws on an
///        absent key rather than silently dropping T_e from E_cons).
///
/// The keys are open-schema (not pre-inserted by `Frame(int)`), so the first
/// step inserts and later steps overwrite — the `kDipole` pattern, mirrored
/// from the GPW CPMD twin (src/cpu/gpw/gpw_evaluator.cpp).
/// @param frame     Frame to write.
/// @param te_ev     Fictitious electronic kinetic energy T_e [eV].
/// @param etherm_ev Electronic Nosé–Hoover thermostat energy [eV].
void publish_electronic_energies(Frame& frame, double te_ev, double etherm_ev)
{
    if (!frame.meta.contains(kEnergyElectronKinetic.key))
    {
        frame.meta.insert(kEnergyElectronKinetic, te_ev);
    }
    else
    {
        frame.meta.set(kEnergyElectronKinetic, te_ev);
    }
    if (!frame.meta.contains(kEnergyElectronThermostat.key))
    {
        frame.meta.insert(kEnergyElectronThermostat, etherm_ev);
    }
    else
    {
        frame.meta.set(kEnergyElectronThermostat, etherm_ev);
    }
}

} // namespace

// ── Nested driver lifecycle ──────────────────────────────────────────────────

template <typename D>
void MeanFieldMethod<D>::build_on(cpu::Runtime& rt)
{
    this->adopt_parent_units_(rt.context().exec.inherited_units ? *rt.context().exec.inherited_units
                                                                : rt.context().units);
    // Stage wiring needs geometry (internal::IntegralWorkspace dimensions), so
    // each nested solve registers the stage plan on this Runtime itself
    // (drive_scf_core_) and runs every iteration on it — no private backend.
    if (host_runtime_ && host_runtime_ != &rt)
    {
        throw std::logic_error("MeanFieldMethod: already nested on another "
                               "Runtime");
    }
    host_runtime_ = &rt;
    // The one thing a nested build CAN check: Car-Parrinello shares the
    // nuclear clock, and only a `TimestepProvider` in the same loop can
    // publish it. `cpu::md::MD::build()` refuses the missing provider itself;
    // this catches the loop that pushes nothing at all (Evaluate / Minimize),
    // where `cpmd_dt_fs_ = 0` would otherwise propagate the electrons by zero
    // and silently produce a Born-Oppenheimer-looking trajectory with a frozen
    // wavefunction.
    if (cpmd_ && !(cpmd_dt_fs_ > 0.0))
    {
        throw std::runtime_error("MeanFieldMethod: cpmd requires an MD integrator publishing the "
                                 "timestep — no timestep was pushed into this method (nest it at "
                                 "md::Phase::force in a cpu::md::MD loop whose integrator "
                                 "implements TimestepProvider).");
    }
}

template <typename D>
void MeanFieldMethod<D>::destroy_on(cpu::Runtime& rt)
{
    if (host_runtime_ != &rt)
        return;
    reset_built_driver_();
    host_runtime_ = nullptr;
}

template <typename D>
int MeanFieldMethod<D>::run_nested_erased(cpu::Context& ctx, cpu::Frame& f, int budget)
{
    // The ASPC predictor is MD-only, and this is the only place that can see
    // otherwise. `mc::Transaction::rollback` restores a rejected trial's
    // geometry bitwise but cannot notify an evaluator, so the rejected density
    // stays in the history — and the predictor then extrapolates a
    // time-continuous history across an accept/reject jump and corrects it at
    // the loosened `corrector_tol_`. The returned energy becomes a function of
    // configurations the chain never visited, so Metropolis is applied to
    // history-dependent energies and detailed balance breaks silently. (Plain
    // last-density reuse is fine: a guess does not survive convergence.)
    //
    // FIRST, before any SCF work — including the CPMD cold seed and XL-BOMD's
    // engagement below — so a refused configuration costs no solve.
    if (vv10_)
        refuse_with_vv10("a parent loop");
    if (use_predictor_ && ctx.mc.proposal != nullptr)
    {
        throw std::runtime_error("MeanFieldMethod: the ASPC predictor is MD-only — rejected MC "
                                 "moves poison the density history and break detailed balance; "
                                 "build the method without set_predictor() for sampling");
    }
    // XL-BOMD engages here and nowhere else: the auxiliary density lives on
    // the nuclear clock, so the nested entry is both the only place it may
    // propagate and the natural place to refuse a second guess owner (and a
    // dissipation order Table I does not have) before any SCF is spent.
    if (cpmd_ && ctx.exec.trial_evaluation)
    {
        throw std::runtime_error("MeanFieldMethod: Car-Parrinello propagation "
                                 "cannot score reversible trials");
    }
    engage_xl_bomd_();
    if (cpmd_)
    {
        // Production Car-Parrinello step: no SCF at all — a fixed-density
        // evaluation plus one electronic velocity-Verlet advance.
        if (cpmd_alpha_ && cpmd_alpha_->ready())
        {
            cpmd_step_(f, !(ctx.exec.initializing_forces || ctx.exec.trial_evaluation));
            return 0;
        }
        // Cold seed. Validate BEFORE any SCF work so a refused configuration
        // costs a driver build, and so the CPMD gate (not a downstream
        // force-path gate of the same knob) is the one that speaks.
        validate_cpmd_config_();
        DriveOpts opts;
        opts.nested = true;
        opts.apply_aspc = !(ctx.exec.initializing_forces || ctx.exec.trial_evaluation);
        opts.warm_start = opts.apply_aspc;
        opts.forces = true; // CP nuclei need Born-Oppenheimer forces at t = 0
        opts.write_energy = true;
        opts.accumulate = true; // in-plan: the driver zeroed; we are a co-author
        if (budget > 0)
            opts.max_iter = budget;
        drive_scf_(f, nullptr, opts);
        if (!this->converged())
        {
            throw std::runtime_error("MeanFieldMethod: the Car-Parrinello seed SCF did not "
                                     "converge (" +
                                     this->stop_reason() +
                                     ") — CP propagates FROM a stationary state, and seeding off "
                                     "it injects fictitious kinetic energy that never leaves.");
        }
        cpmd_seed_();
        // The electrons have not moved yet: publish zeros so a consumer of
        // `kEnergyElectronKinetic` (cpu::md::CpmdConserved) sees the key from
        // the first step rather than throwing on the seed.
        last_te_ev_ = 0.0;
        last_etherm_ev_ = 0.0;
        publish_electronic_energies(f, last_te_ev_, last_etherm_ev_);
        return iterations_;
    }
    DriveOpts opts;
    opts.nested = true;
    // Force preparation is an evaluation, not a tick of the nuclear clock.
    // Bypass both history-based guesses and all predictor/XL history writes.
    opts.apply_aspc = !(ctx.exec.initializing_forces || ctx.exec.trial_evaluation);
    // A minimizer's line-search trial still warm-starts from (and leaves) the
    // plain last density: it may become the committed evaluation
    // (`trial_invariant`). MC trials and force preparation stay cold.
    opts.warm_start = opts.apply_aspc || ctx.opt.line_search_trial;
    // The outer loop's per-phase force policy, ANDed down the Context by the
    // Runtime: an energy-only phase (MC's trial `energy`) skips the whole
    // gradient — for a QM method the dominant cost of the sweep.
    opts.forces = compute_force_ && ctx.exec.forces_requested;
    opts.write_energy = true;
    // THE in-plan entry: the hosting driver owns zeroing (ZeroForces @ -1000,
    // ZeroEnergy @ -999), so every write below is `+=` and a classical
    // potential co-bound in the same phase keeps its contribution. Overwriting
    // here is what made "electronic structure x molecular mechanics" silently
    // drop whichever source ran first.
    opts.accumulate = true;
    // The parent loop consumes this energy and gradient without looking at
    // converged(). Only a budget below the method's own cap asks for a
    // truncated solve.
    if (budget > 0)
        opts.max_iter = budget;
    opts.unconverged = budget > 0 && budget < max_iter_ ? Unconverged::accept : Unconverged::refuse;
    drive_scf_(f, nullptr, opts);
    return iterations_;
}

// ── XL-BOMD engagement: refuse a second guess owner, seat the propagators ────

template <typename D>
void MeanFieldMethod<D>::engage_xl_bomd_()
{
    if (!xl_bomd_)
    {
        // Turned off (or never on): drop any history so a later re-enable
        // starts a fresh trajectory instead of splicing across the gap.
        xl_alpha_.reset();
        xl_beta_.reset();
        return;
    }
    // Competing guess owners. ASPC extrapolates a polynomial through past
    // densities and CP propagates the coefficients, while XL propagates an
    // auxiliary density with its own equation of motion — each answers "what
    // is the density now", so running two means two answers. `GPWEvaluator`
    // refuses the same pairs.
    if (use_predictor_)
    {
        throw std::invalid_argument("MeanFieldMethod: xl_bomd and the ASPC density predictor are "
                                    "mutually exclusive (ASPC extrapolates past densities; XL-BOMD "
                                    "propagates an auxiliary density). Drop set_predictor(...) or "
                                    "XL-BOMD.");
    }
    if (cpmd_)
    {
        throw std::invalid_argument("MeanFieldMethod: xl_bomd and cpmd are mutually exclusive "
                                    "(Car-Parrinello propagates the orbital coefficients and never "
                                    "re-converges the SCF that XL-BOMD would guess for). Clear one.");
    }

    // Seat the propagators (the constructor is the Table-I lookup, so an
    // unsupported dissipation order throws here — before the first SCF —
    // rather than after the first converged solve). A changed `xl_bomd_k`
    // re-seats: the history belongs to one recursion, not two.
    const bool dual_channel = (spin_ == SpinType::Unrestricted) || (spin_ == SpinType::RestrictedOpen);
    if (!xl_alpha_ || xl_alpha_->order() != xl_bomd_k_)
    {
        xl_alpha_.emplace(xl_bomd_k_);
        if (dual_channel)
        {
            xl_beta_.emplace(xl_bomd_k_);
        }
        else
        {
            xl_beta_.reset();
        }
    }
}

// ── Car–Parrinello (cpmd = true) ─────────────────────────────────────────────

template <typename D>
void MeanFieldMethod<D>::set_timestep(double dt_fs)
{
    if (!(dt_fs > 0.0) || !std::isfinite(dt_fs))
    {
        throw std::invalid_argument("MeanFieldMethod::set_timestep: nuclear timestep must be finite "
                                    "and > 0 (fs), got " +
                                    std::to_string(dt_fs));
    }
    cpmd_dt_fs_ = dt_fs;
}

template <typename D>
void MeanFieldMethod<D>::validate_cpmd_config_() const
{
    // Spin shapes that are not a pair of independently propagated coefficient
    // matrices. ROHF/ROKS share one set of spatial orbitals between the
    // channels (the extended Lagrangian is a different constrained problem);
    // GHF propagates two-component spinors (the RATTLE metric is the spinor
    // overlap). Neither is "RHF with more columns".
    if (spin_ == SpinType::RestrictedOpen)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd is not supported for ROHF/ROKS — the "
                                    "restricted-open channels share one set of spatial orbitals, so "
                                    "there are no independent alpha/beta coefficients to propagate. "
                                    "Use RHF/RKS (occ = 2) or UHF/UKS (dual channel, occ = 1).");
    }
    if (spin_ == SpinType::Generalized)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd is not supported for GHF — Car-Parrinello "
                                    "on a two-component spinor manifold is new physics (the "
                                    "constraint metric is the spinor overlap), not RHF with twice the "
                                    "columns. Use RHF/RKS or UHF/UKS.");
    }

    // Competing density propagators: ASPC extrapolates the density across
    // nuclear steps while CP propagates the coefficients — running both means
    // two answers to "what is P now". The GPW twin refuses the same pair.
    if (use_predictor_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd and the ASPC density predictor are "
                                    "mutually exclusive (ASPC extrapolates the density; CP propagates "
                                    "the coefficients). Drop set_predictor(...) or CP.");
    }
    if (xl_bomd_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd and xl_bomd are mutually exclusive "
                                    "(XL-BOMD propagates an auxiliary density to guess an SCF that a "
                                    "CP production step never runs). Clear one.");
    }

    // Fock builds / one-electron operators the CP force does not cover.
    if (ri_ != RI::None)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd excludes density fitting — the analytic "
                                    "gradient of a density-fitted energy needs the 2-/3-center "
                                    "derivative integrals, which ScfGradient does not carry.");
    }
    if (x2c_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd is not supported with x2c — the "
                                    "production step rebuilds the non-relativistic core "
                                    "(compute_pvp = false) and never forms h^X2C. Analytic x2c "
                                    "forces are wired through forces(), not this propagator.");
    }
    if (solvent_eps_ > 0.0)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd is not supported with a continuum solvent "
                                    "— the reaction field is a fixed-point of the SCF density, which "
                                    "a propagated density never solves. Set solvent_eps_ = 0.");
    }
    if (mom_ != MomStyle::Off)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd and mom != Off are mutually exclusive — "
                                    "maximum-overlap occupation re-selects the occupied subspace at "
                                    "every diagonalization, and a CP production step never "
                                    "diagonalizes.");
    }
    if (soscf_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd and soscf are mutually exclusive — SOSCF "
                                    "is a second-order accelerator for the SCF loop that a CP "
                                    "production step deliberately does not run.");
    }
    if (!point_charges_.empty())
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd with QM/MM point charges is not "
                                    "productized — the embedding force on the MM sites and the "
                                    "electron-MM Pulay response at a non-stationary density are the "
                                    "whole QM/MM x CPMD integration, not a flag. Clear "
                                    "point_charges.");
    }
    if (external_field_[0] != 0.0 || external_field_[1] != 0.0 || external_field_[2] != 0.0)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd with a uniform external field is not "
                                    "productized — clear external_field.");
    }

    // Energy terms the CP functional does not carry. `ScfGradient` now has
    // analytic D3(BJ)/D4 legs (BOMD is conservative with them), but the CP
    // step evaluates `mean_field_energy_at_density`, which folds in no E_disp
    // — so under CP the dispersion would be a force with no energy, the exact
    // mirror of the BOMD defect this refusal was written for. Lifting it means
    // adding E_disp to the CP total and to the conserved-energy bookkeeping,
    // not deleting these lines.
    if (dispersion_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd with d4 is refused — the "
                                    "Car-Parrinello energy functional carries no E_disp, so a "
                                    "dispersion force would be work done against an energy the "
                                    "conserved quantity never sees. Use set_dispersion(std::nullopt).");
    }

    // Propagator parameters (validated here so a bad mu is reported before a
    // full seed SCF is spent).
    if (!(cpmd_mu_ > 0.0) || !std::isfinite(cpmd_mu_))
        throw std::invalid_argument("MeanFieldMethod: cpmd_mu must be finite and > 0 (a.u. mass)");
    if (cpmd_thermostat_)
    {
        if (!(cpmd_ekin_target_ha_ > 0.0) || !std::isfinite(cpmd_ekin_target_ha_))
        {
            throw std::invalid_argument("MeanFieldMethod: cpmd_thermostat requires "
                                        "cpmd_ekin_target_ha finite and > 0 (Hartree)");
        }
        if (!(cpmd_tau_e_ > 0.0) || !std::isfinite(cpmd_tau_e_))
        {
            throw std::invalid_argument("MeanFieldMethod: cpmd_thermostat requires cpmd_tau_e finite "
                                        "and > 0 (fs)");
        }
    }
    if (!compute_force_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd requires set_compute_force(true) — the "
                                    "nuclei are integrated from the CP force, so a force-free CP "
                                    "step would move nothing and conserve nothing.");
    }
}

template <typename D>
void MeanFieldMethod<D>::cpmd_seed_()
{
    // A near-singular overlap makes the holonomic constraint CᵀSC = I
    // ill-conditioned, so the propagated coefficients drift off the manifold.
    // Discovered while driving (the drop count is known only after the seed
    // SCF built X), hence runtime_error rather than invalid_argument.
    if (n_dropped_ > 0)
    {
        throw std::runtime_error(
            "MeanFieldMethod: cpmd cannot seed from a wavefunction with " + std::to_string(n_dropped_) +
            " dropped overlap direction(s) (lindep_threshold = " + std::to_string(lindep_threshold_) +
            ") — the RATTLE metric CᵀSC = I is ill-conditioned there. "
            "Lower set_linear_dependency_threshold or use a less redundant basis.");
    }
    if (n_alpha_ < 1)
    {
        throw std::runtime_error("MeanFieldMethod: cpmd seed requires at least one occupied alpha "
                                 "orbital to propagate.");
    }
    const int n = static_cast<int>(C_alpha_.shape()[0]);
    if (n < 1 || static_cast<int>(C_alpha_.shape()[1]) < n_alpha_)
    {
        throw std::runtime_error("MeanFieldMethod: cpmd seed: the converged alpha MO set has "
                                 "fewer columns than occupied orbitals.");
    }

    // Occupied columns only. They are S-orthonormal by construction on both
    // the Löwdin and the canonical-orthogonalization paths (CᵀSC = I is what
    // the generalized eigensolver returns), which is exactly the seed
    // contract of `electronic::Cpmd::seed`.
    const auto occupied = [](const RealMatrix& C, int n_occ, int n_basis) {
        RealMatrix out = xt::zeros<double>({n_basis, n_occ});
        for (int mu = 0; mu < n_basis; ++mu)
        {
            for (int i = 0; i < n_occ; ++i)
                out(mu, i) = C(mu, i);
        }
        return out;
    };

    cpmd_alpha_.emplace(cpmd_mu_);
    if (cpmd_thermostat_)
        cpmd_alpha_->set_thermostat(cpmd_ekin_target_ha_, cpmd_tau_e_);
    cpmd_alpha_->seed(occupied(C_alpha_, n_alpha_, n));

    // UHF/UKS: the beta channel is independent (occ = 1 each). A doublet with
    // no beta electrons simply has no beta propagator.
    if (spin_ == SpinType::Unrestricted && n_beta_ > 0)
    {
        if (static_cast<int>(C_beta_.shape()[1]) < n_beta_)
        {
            throw std::runtime_error("MeanFieldMethod: cpmd seed: the converged beta MO set has "
                                     "fewer columns than occupied beta orbitals.");
        }
        cpmd_beta_.emplace(cpmd_mu_);
        if (cpmd_thermostat_)
            cpmd_beta_->set_thermostat(cpmd_ekin_target_ha_, cpmd_tau_e_);
        cpmd_beta_->seed(occupied(C_beta_, n_beta_, n));
    }
    else
    {
        cpmd_beta_.reset();
    }
}

template <typename D>
void MeanFieldMethod<D>::cpmd_step_(Frame& frame, bool advance_electrons)
{
    if (xc_type_ == xc::XCType::Custom && exact_exchange_.value_or(0.0) > 0)
        throw std::invalid_argument("Custom XC: exact-exchange overrides are unsupported");
    // A production Car-Parrinello step is NOT the stage Plan: DIIS,
    // diagonalization and the density rebuild are exactly what CP skips, and
    // `DriveOpts.max_iter = 0` cannot express "build one Fock at a given
    // density" (the loop body would never run, so no Fock would be built).
    // Drive `internal::HamiltonianBuilder` directly — the precedent is the
    // de-shift epilogue in drive_scf_core_.
    const cpu::internal::OpenPositions open(frame);

    // Preparing forces must not change the electronic trajectory, even when
    // geometry transport changes C or the tangent velocity. Work on copies
    // only for that infrequent evaluation; production steps retain the state.
    auto setup_alpha = advance_electrons ? decltype(cpmd_alpha_){} : cpmd_alpha_;
    auto setup_beta = advance_electrons ? decltype(cpmd_beta_){} : cpmd_beta_;
    auto& alpha_state = advance_electrons ? cpmd_alpha_ : setup_alpha;
    auto& beta_state = advance_electrons ? cpmd_beta_ : setup_beta;
    if (!alpha_state)
        throw std::logic_error("Car-Parrinello step without seeded electrons");
    auto* const alpha = &*alpha_state;
    // Null for a closed shell and for a beta channel without electrons.
    auto* const beta = (beta_state && beta_state->ready()) ? &*beta_state : nullptr;

    restricted_ = (spin_ == SpinType::Restricted);
    is_hf_ = (method_ == MeanFieldType::HF);
    const bool restricted = restricted_;
    const bool is_hf = is_hf_;

    // 1. Integrals at the new geometry (ERI is direct; CP never needs the
    //    dense tensor, and the guards already refused every knob that would).
    const internal::IntegralView ints = rebuild_integrals_(frame, /*compute_pvp=*/false);
    const int n = ints.n_basis;
    S_ = ints.S;
    Hcore_ = ints.Hcore;
    v_nuc_ = ints.V_nuc;
    n_basis_ = n;

    // 2. Löwdin-transport the coefficients under the NEW metric (a geometry
    //    change is not a dynamics step) and project the electronic velocity
    //    back onto the constraint manifold.
    alpha->align_to_overlap(S_);
    if (beta)
        beta->align_to_overlap(S_);

    // 3. Density from the propagated coefficients. Restricted folds occ = 2
    //    into the alpha channel (the loop's convention: P_alpha carries the
    //    factor-2 closed-shell density and P_beta aliases it).
    const RealMatrix& C_a = alpha->C();
    const int n_occ_a = static_cast<int>(C_a.shape()[1]);
    RealMatrix P_a = linalg::build_density_matrix(C_a, n_occ_a, n, restricted ? 2.0 : 1.0);
    RealMatrix P_b;
    if (restricted)
    {
        P_b = P_a;
    }
    else if (beta)
    {
        const RealMatrix& C_b = beta->C();
        P_b = linalg::build_density_matrix(C_b, static_cast<int>(C_b.shape()[1]), n, 1.0);
    }
    else
    {
        P_b = xt::zeros<double>({n, n});
    }

    // 4. One Fock/KS build at that fixed density.
    internal::HamiltonianBuilder hb;
    hb.prepare(ints, is_hf, xc_type_, exact_exchange_.value_or(-1.0), grid_level_, n_radial_, n_angular_,
               /*fixed_grid=*/nullptr, ri_, aux_basis_, coulomb_, cfmm_order_, cfmm_threshold_, max_memory_mb_, mpi_);
    const internal::FockResult fock = hb.step(ints, restricted, P_a, P_b, xc_functional_.get());
    F_alpha_ = fock.F_alpha;
    F_beta_ = fock.F_beta;
    J_ = fock.J;
    e_xc_grid_ = fock.E_xc_grid;
    e_exact_exchange_ = fock.E_exact_exchange;
    int_n_alpha_ = fock.int_n_alpha;
    int_n_beta_ = fock.int_n_beta;
    // Solvent / dispersion are refused under cpmd; keep the members honest.
    e_solvent_ = 0;
    e_pcm_fock_half_ = 0;
    e_disp_ = 0;

    // 5. The same four-branch functional the SCF loop evaluates, at a density
    //    that is both the Fock's input and this step's output.
    const internal::MeanFieldEnergy e =
        internal::mean_field_energy_at_density(restricted, is_hf, Hcore_, F_alpha_, F_beta_, J_, P_a, P_b, e_xc_grid_,
                                               e_exact_exchange_, v_nuc_, e_solvent_, e_pcm_fock_half_);
    e_total_ = e.total;
    e_one_ = e.one_electron;
    e_coulomb_ = e.coulomb;
    P_alpha_ = P_a;
    P_beta_ = P_b;

    // 6. Nuclear forces at the propagated (non-stationary) state: the Pulay
    //    weight is the full Lagrange-multiplier form, not sum_i eps_i c_i c_i^T.
    //    Accumulate with `+=`: MD zeroes forces and energy at pre_force, so
    //    this method is one contributor among however many the loop binds.
    // No D4 dispersion leg here (`false`): the Car-Parrinello energy
    // functional evaluated at step 5 — `mean_field_energy_at_density` — carries
    // no E_disp (e_disp_ is zeroed above), so its gradient must not carry one
    // either. `validate_cpmd_config_` rejects d4 before this point, so
    // the flag is false anyway; the literal is what keeps force and energy
    // describing the same surface if that refusal is ever lifted without also
    // folding E_disp into the CP total.
    internal::ScfGradient gradient{method_,
                                   spin_,
                                   xc_type_,
                                   grid_level_,
                                   n_radial_,
                                   n_angular_,
                                   /*dispersion=*/std::nullopt,
                                   xc_functional_.get()};
    const RealMatrix empty;
    last_grad_ = gradient.compute_at_density(frame, ints, C_a, F_alpha_, restricted || !beta ? empty : beta->C(),
                                             restricted ? empty : F_beta_, e_total_);
    // The CP step is only ever reached from the in-plan entry, so it accumulates.
    publish_forces_(frame, /*accumulate=*/true);

    // 7. Advance the electrons one velocity-Verlet + RATTLE step on the
    //    nuclear clock, then publish the adiabaticity signal. Closed shell is
    //    one channel at occ = 2; UHF/UKS are two channels at occ = 1 each and
    //    T_e is their sum.
    if (advance_electrons)
        alpha->advance(F_alpha_, S_, cpmd_dt_fs_, restricted ? 2.0 : 1.0);
    double te_ha = alpha->kinetic_ha();
    double etherm_ha = alpha->thermostat_energy_ha();
    if (beta)
    {
        if (advance_electrons)
            beta->advance(F_beta_, S_, cpmd_dt_fs_, /*occ=*/1.0);
        te_ha += beta->kinetic_ha();
        etherm_ha += beta->thermostat_energy_ha();
    }
    last_te_ev_ = te_ha * units::kHartreeInEv;
    last_etherm_ev_ = etherm_ha * units::kHartreeInEv;
    publish_electronic_energies(frame, last_te_ev_, last_etherm_ev_);

    // The defining CP signature: zero SCF iterations, forever after the seed.
    iterations_ = 0;
}

#define ATV_INST_MEAN_FIELD(T)                                                                                         \
    template void MeanFieldMethod<T>::build_on(cpu::Runtime& rt);                                                      \
    template void MeanFieldMethod<T>::destroy_on(cpu::Runtime& rt);                                                    \
    template int MeanFieldMethod<T>::run_nested_erased(cpu::Context& ctx, cpu::Frame& f, int budget);                  \
    template void MeanFieldMethod<T>::engage_xl_bomd_();                                                               \
    template void MeanFieldMethod<T>::set_timestep(double dt_fs);                                                      \
    template void MeanFieldMethod<T>::validate_cpmd_config_() const;                                                   \
    template void MeanFieldMethod<T>::cpmd_seed_();                                                                    \
    template void MeanFieldMethod<T>::cpmd_step_(Frame& frame, bool advance_electrons);

ATV_INST_MEAN_FIELD(RHF)
ATV_INST_MEAN_FIELD(ROHF)
ATV_INST_MEAN_FIELD(UHF)
ATV_INST_MEAN_FIELD(GHF)
ATV_INST_MEAN_FIELD(RKS)
ATV_INST_MEAN_FIELD(UKS)
ATV_INST_MEAN_FIELD(ROKS)

#undef ATV_INST_MEAN_FIELD

} // namespace ATV::cpu::scf
