/// @file cpu/driver/outcome_policy.h
/// @brief OutcomePolicy — "does this iteration count?", the loop's second policy slot.
///
///   - `Criterion`     — should the loop stop?        (`component/criterion.h`)
///   - `OutcomePolicy` — does this iteration count?   (here)
///
/// The accept/reject test of Monte Carlo is not a termination: a rejected trial discards one
/// iteration's work and the loop continues. `cpu::mc::MC` attaches `Metropolis` in its constructor.
///
/// The policy decides; whoever recorded the change undoes it. `Metropolis` does not touch the frame:
/// it reads an energy and returns `Outcome::Rollback`. The preset that owns the changeset
/// (`mc::Transaction`, published on `ctx.mc.proposal` by the Mover) performs the undo, so the policy
/// reads the verb only to choose the acceptance rule.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/random.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

namespace ATV::cpu
{

/// @brief Per-iteration commit/rollback policy. Asked once, after the stages have run.
///
/// Like `Criterion` it sees a `LoopState` and never a phase, so one policy serves any workflow.
class OutcomePolicy
{
  public:
    virtual ~OutcomePolicy() = default;

    /// @brief Stable identifier, for diagnostics.
    [[nodiscard]] virtual const char* name() const = 0;

    /// @brief Reset to a fresh run's initial state.
    ///
    /// Called once per `run()` that starts a new chain (not on a continuation), after
    /// the bootstrap pass, so a policy can seed itself from the initial configuration.
    /// @param s The loop state after the bootstrap pass.
    virtual void on_start(const cpu::LoopState& s) { (void)s; }

    /// @brief Keep or discard the iteration that just ran.
    /// @param s State after this iteration's stages. `s.frame` holds the TRIAL state.
    /// @return `Commit` to keep it, `Rollback` to have the caller undo it.
    virtual Outcome after_stages(const cpu::LoopState& s) = 0;
};

/// @brief Metropolis acceptance for canonical and binary semigrand trials.
///
/// For a symmetric proposal the log weight is −(ΔU − ΔN_B Δμ)/(k_B T).
/// A displacement has ΔN_B = 0. Only physical energy U is retained on acceptance.
class Metropolis : public OutcomePolicy
{
  public:
    /// @brief Construct a canonical or semigrand acceptance test.
    ///
    /// **Borrows** the RNG rather than seeding its own, and that is load-bearing: the
    /// Mover draws its displacements from the same stream (published on `ctx.mc.rng`),
    /// so the move proposals and the acceptance draws interleave in one reproducible
    /// sequence. Giving the policy a private generator would silently change every
    /// trajectory a given seed produces.
    ///
    /// @param temperature_K Ensemble temperature in run units (must be > 0).
    /// @param rng The run's single RNG stream. Must outlive this policy (the driver owns
    ///        it and publishes it on the Context).
    /// @param delta_mu Optional μ_B − μ_A in run energy units. Zero still selects semigrand sampling.
    Metropolis(AccReal temperature_K, std::mt19937_64& rng, std::optional<AccReal> delta_mu = std::nullopt)
        : temperature_(temperature_K), rng_(rng), delta_mu_(delta_mu)
    {
        if (!std::isfinite(temperature_K) || temperature_K <= static_cast<AccReal>(0))
            throw std::invalid_argument("Metropolis: temperature must be > 0 in run units");
        if (delta_mu && !std::isfinite(*delta_mu))
            throw std::invalid_argument("Metropolis: delta_mu must be finite");
    }

    /// @brief Chemical potential difference in run energy units, absent for NVT.
    [[nodiscard]] std::optional<AccReal> delta_mu() const noexcept { return delta_mu_; }

    /// @brief Stable identifier, for diagnostics.
    /// @return `"metropolis"`.
    [[nodiscard]] const char* name() const override { return "metropolis"; }

    /// @brief Bootstrap invariant: seed the reference energy from the INITIAL
    ///        configuration, before any trial move. Without this the first ΔE is
    ///        measured against zero and is meaningless.
    /// @param s Loop state after the bootstrap pass; `s.frame.meta.get(kEnergy)` [run energy units] is
    ///        the initial configuration's energy.
    void on_start(const cpu::LoopState& s) override { e_cur_ = s.frame.meta.get(kEnergy); }

    /// @brief Apply the acceptance test to the trial energy now in the frame.
    ///
    /// `exp(-βΔE)` is the acceptance factor of a symmetric canonical trial, which changes neither the
    /// volume nor the particle number. A `Box` trial needs the `P·ΔV` and `N·ln(V'/V)` terms, an
    /// `Insert`/`Delete` trial the `V/(Λ³N)` chemical-potential prefactor. Those verbs throw and
    /// name the policy to use: `NptMetropolis` (`cpu/montecarlo/npt_mc.h`) or `GcmcMetropolis`
    /// (`cpu/montecarlo/gcmc.h`).
    ///
    /// @param s Loop state; `s.frame.meta.get(kEnergy)` is the trial energy
    ///        [run energy units] and `s.runtime.mc.proposal` carries the trial verb.
    /// @return `Commit` on accept, `Rollback` on reject — and always
    ///         `Rollback`, with no draw, for an empty (`None`) proposal.
    /// @throws std::runtime_error when the proposal is not published, or on a
    ///         `Box` / `Insert` / `Delete` trial verb (no canonical rule).
    Outcome after_stages(const cpu::LoopState& s) override
    {
        const mc::Transaction* txn = s.runtime.mc.proposal;
        if (txn == nullptr)
        {
            throw std::runtime_error("Metropolis: ctx.mc.proposal not published — must run under an "
                                     "MC preset");
        }
        AccReal chemical_work = 0;
        switch (txn->verb())
        {
        case mc::Transaction::Verb::None:
            // An empty proposal (TranslateMove on `nlocal() == 0`, InsertDeleteMove deleting from N
            // == 0) is
            // rejected without a Boltzmann draw. It counts as an attempt.
            ++n_attempts_;
            return Outcome::Rollback;
        case mc::Transaction::Verb::Displace:
            break;
        case mc::Transaction::Verb::AtoB:
        case mc::Transaction::Verb::BtoA:
            if (!delta_mu_)
                throw std::runtime_error("Metropolis: transmutation requires set_semigrand");
            chemical_work = txn->verb() == mc::Transaction::Verb::AtoB ? *delta_mu_ : -*delta_mu_;
            break;
        case mc::Transaction::Verb::Box:
            throw std::runtime_error("Metropolis: no canonical (NVT) acceptance rule for a Box "
                                     "trial verb — configure MC with set_npt for the P*dV and "
                                     "N*ln(V'/V) terms.");
        case mc::Transaction::Verb::Insert:
        case mc::Transaction::Verb::Delete:
            throw std::runtime_error("Metropolis: no canonical (NVT) acceptance rule for an "
                                     "Insert/Delete trial verb — configure MC with set_gcmc for "
                                     "the V/(Lambda^3 N) chemical-potential prefactor.");
        }
        const AccReal e_trial = s.frame.meta.get(kEnergy);
        const AccReal dE = e_trial - e_cur_ - chemical_work;
        const double correction = txn->require_log_proposal_ratio();
        ++n_attempts_;
        const double beta = 1.0 / s.runtime.units.thermal_energy(temperature_);
        if (correction != -std::numeric_limits<double>::infinity() && accept_(correction - beta * dE))
        {
            e_cur_ = e_trial; // the frame already holds the move
            ++n_accepts_;
            return Outcome::Commit;
        }
        return Outcome::Rollback;
    }

    /// @brief Energy of the current (last-accepted) configuration.
    /// @return Energy [run energy units].
    [[nodiscard]] AccReal current_energy() const { return e_cur_; }

    /// @brief Total trial moves attempted (lifetime).
    /// @return Attempt count.
    [[nodiscard]] long long attempts() const { return n_attempts_; }

    /// @brief Total trial moves accepted (lifetime).
    /// @return Accept count.
    [[nodiscard]] long long accepts() const { return n_accepts_; }

    /// @brief Accepted fraction of attempted moves, in [0,1] (0 if none attempted).
    [[nodiscard]] double acceptance_ratio() const
    {
        return n_attempts_ > 0 ? static_cast<double>(n_accepts_) / static_cast<double>(n_attempts_) : 0.0;
    }

  private:
    bool accept_(double log_ratio)
    {
        if (log_ratio >= 0.0)
            return true;
        random::UniformReal u(0.0, 1.0);
        return u(rng_) < std::exp(log_ratio);
    }

    AccReal temperature_;  ///< Ensemble temperature in run units.
    std::mt19937_64& rng_; ///< The run's single RNG stream, shared with the Mover.
    std::optional<AccReal> delta_mu_;
    AccReal e_cur_ = 0;        ///< Energy of the last accepted state [run energy units].
    long long n_attempts_ = 0; ///< Trial moves attempted (lifetime).
    long long n_accepts_ = 0;  ///< Trial moves accepted (lifetime).
};

} // namespace ATV::cpu
