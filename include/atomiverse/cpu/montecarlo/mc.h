/// @file cpu/montecarlo/mc.h
/// @brief CPU equilibrium Monte Carlo driver and shared sampling lifecycle.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

namespace ATV::cpu::mc
{
class WangLandau;

/// Runs equilibrium Monte Carlo trials using a mover and an outcome policy.
class MC : public Driver<ATV::sampling::Phase>
{
  public:
    explicit MC(std::uint64_t seed = 0);
    MC(AccReal temperature_K, std::uint64_t seed);
    ~MC() override;
    MC(const MC&) = delete;
    MC& operator=(const MC&) = delete;
    MC(MC&&) = delete;
    MC& operator=(MC&&) = delete;

    void set_nvt(AccReal temperature_K);
    /// @brief Sample binary labels at fixed particle count, volume and temperature.
    /// @param temperature Temperature in run units.
    /// @param delta_mu Chemical potential μ_B − μ_A in run energy units.
    void set_semigrand(AccReal temperature, AccReal delta_mu);
    void set_npt(AccReal temperature_K, AccReal pressure);
    void set_gcmc(AccReal temperature_K, AccReal mu, AccReal mass);
    /// @brief Inspect the installed Wang–Landau policy until replacement.
    /// @return Active policy, or throw if another ensemble is selected.
    const WangLandau& wang_landau() const;

    /// @brief Replace the acceptance policy and restart its energy reference.
    /// @param policy New policy for the installed mover.
    /// @throws std::invalid_argument if a built plan would enter or leave semigrand sampling.
    template <typename P>
    void set_outcome(P&& policy)
    {
        // The mover contract and the energy stage's force request are fixed at build time.
        if (this->is_built() && semigrand_(&policy) != semigrand_(this->outcome_.get()))
            throw std::invalid_argument("MC: choose semigrand sampling and its mover before build()");
        Driver<ATV::sampling::Phase>::set_outcome(std::forward<P>(policy));
        bootstrapped_ = false;
    }

    /// Advance up to budget trials or kinetic events. Consecutive calls on
    /// the same Frame continue the run. An absorbing state stops early.
    BigInt run(cpu::Frame& frame, BigInt budget);
    void build_on(cpu::Runtime& runtime) override;
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget) override;

    /// Install one proposal generator. Use MoveSelector to mix moves.
    template <typename M>
        requires(!std::is_lvalue_reference_v<M>)
    void set_mover(M&& mover)
    {
        this->set_singular_default_owned_(std::forward<M>(mover), mover_set_, "set_mover");
    }

    template <typename M>
    void set_mover_ref(M& mover)
    {
        this->set_singular_default_ref_(mover, mover_set_, "set_mover_ref");
    }

    template <typename M>
    void set_mover(M&) = delete;

    bool changed_connectivity() const noexcept { return changed_connectivity_; }

    virtual AccReal current_energy() const;
    AccReal current_volume() const noexcept { return current_volume_; }
    long long attempts() const;
    long long accepts() const;
    long long attempts(Transaction::Verb verb) const;
    long long accepts(Transaction::Verb verb) const;
    double acceptance_ratio() const;
    double acceptance_ratio(Transaction::Verb verb) const;

  protected:
    /// Construct the shared loop without equilibrium stage components.
    struct EmptyPlan
    {
    };
    MC(std::uint64_t seed, EmptyPlan /*unused*/);

    virtual void prepare_sampling_(cpu::Runtime& runtime, cpu::Frame& frame);
    /// Return false to finish without consuming an iteration or observing it.
    virtual bool advance_step_(cpu::Runtime& runtime, cpu::Frame& frame, BigInt step);
    [[nodiscard]] std::mt19937_64& rng_stream_() noexcept { return rng_; }
    [[nodiscard]] Transaction& transaction_() noexcept { return proposal_; }

    virtual void require_trial_statistics_() const {}

    void install_defaults() override;
    void validate_components() const override;
    bool phase_wants_forces(ATV::sampling::Phase phase) const override;

  private:
    [[nodiscard]] static bool semigrand_(const cpu::OutcomePolicy* outcome);
    bool phase_wants_stress(ATV::sampling::Phase phase) const override { return phase != ATV::sampling::Phase::energy; }
    void publish_schedule_(cpu::Context& context) override;
    BigInt advance_(cpu::Runtime& runtime, cpu::Frame& frame, BigInt budget);
    void score_(cpu::Runtime& runtime, BigInt step);

    std::mt19937_64 rng_;
    Transaction proposal_;
    bool changed_connectivity_ = false;
    std::optional<std::string> mover_set_;
    bool bootstrapped_ = false;
    AccReal current_energy_ = 0;
    AccReal current_volume_ = 0;
    static constexpr std::size_t kNVerbs = static_cast<std::size_t>(Transaction::Verb::BtoA) + 1;
    std::array<long long, kNVerbs> attempts_{};
    std::array<long long, kNVerbs> accepts_{};
};

} // namespace ATV::cpu::mc
