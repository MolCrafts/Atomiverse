/// @file cpu/montecarlo/gibbs.h
#pragma once

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/montecarlo/mc.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace ATV::cpu::mc
{
/// @brief Particle and volume exchange between two independent periodic boxes.
///
/// Each box owns its evaluation plan. Evaluators must support changing populations,
/// including zero atoms, and have no persistent trial history.
class Gibbs final : private MC
{
  public:
    /// @brief Uniform volume exchange at fixed total volume.
    struct VolumeExchange
    {
        double dv_max;      ///< Positive half-width in run length cubed.
        double probability; ///< Probability of choosing volume exchange in (0, 1].
    };

    /// @brief One attempt. Empty donors and invalid volumes leave energy and log ratio unset.
    struct Trial
    {
        std::optional<int> donor;           ///< Donor box for a particle transfer.
        std::optional<double> delta_volume; ///< Signed proposal for box 0 [length cubed].
        std::optional<TagInt> tag;
        std::optional<std::array<double, 3>> position; ///< Proposed Cartesian site [length].
        std::optional<double> delta_energy;            ///< Joint energy change [energy].
        std::optional<double> log_ratio;               ///< Unclipped log acceptance ratio.
        bool accepted = false;
    };

    /// @brief Start a random stream for both boxes.
    /// @param temperature Positive common temperature in run units.
    /// @param seed Seed for selection, proposal and acceptance draws.
    /// @param volume Omit for particle transfers only. Probability one fixes both counts.
    Gibbs(double temperature, std::uint64_t seed, std::optional<VolumeExchange> volume = std::nullopt);

    /// @return Volume proposal settings, absent for transfer-only sampling.
    [[nodiscard]] const std::optional<VolumeExchange>& volume_exchange() const { return volume_; }

    /// @brief Select the common unit system before the first run.
    /// @param style Run unit style.
    void set_units(std::string_view style);

    /// @brief Register an independently owned list and disable spatial sorting.
    /// @param box Box index (0 or 1).
    /// @param list Neighbor provider with a cutoff covering the box's evaluators.
    template <class N>
    void set_neighbor(int box, N&& list)
    {
        auto& plan = configurable(box);
        list.forbid_row_reordering();
        plan.set_neighbor(std::forward<N>(list));
        has_list_[box] = true;
    }

    /// @brief Add an independently owned energy evaluator.
    /// @param box Box index (0 or 1).
    /// @param evaluator Deterministic energy component for variable populations.
    template <class E>
    void set_evaluator(int box, E&& evaluator)
    {
        auto& plan = configurable(box);
        if (!evaluator.provides_energy() || !evaluator.trial_invariant() || evaluator.frequency() > 1)
            throw std::invalid_argument("Gibbs requires a trial-invariant energy evaluator on every attempt");
        plan.set_evaluator(std::forward<E>(evaluator));
    }

    /// @brief Score both boxes and jointly accept or reject each trial.
    /// Both Frames must leave room for the next tag, even for zero trials.
    /// The maximum TagInt is reserved (2^31 - 1 for smallbig, 2^63 - 1 for bigbig).
    /// After editing coordinates externally, use zero trials to refresh outputs.
    /// @param a First unbonded Frame, with explicit unique tags and positive masses.
    /// @param b Second Frame with matching columns, units and disjoint tags.
    /// @param n_trials Number of attempts. Zero scores the starting pair.
    void run(Frame& a, Frame& b, BigInt n_trials);

    /// @return Number of attempts, including invalid proposals, across all calls.
    [[nodiscard]] BigInt attempts() const { return attempts_; }
    /// @return Number of jointly accepted trials across all calls.
    [[nodiscard]] BigInt accepts() const { return accepts_; }
    /// @return Last completed attempt, absent before the first draw.
    [[nodiscard]] const std::optional<Trial>& last() const { return last_; }

  private:
    // A volume-only batch keeps the same owners and row order throughout.
    class BoxPlan final : public Evaluate
    {
      public:
        void score(Frame& frame, bool fixed_population, bool needs_tag_index);
        void on_rollback();
        using Evaluate::flush_live_;
    };

    Evaluate& configurable(int box);
    [[nodiscard]] std::int64_t validate(const Frame& a, const Frame& b) const;

    std::array<BoxPlan, 2> plans_;
    std::array<bool, 2> has_list_{};
    std::array<bool, 2> needs_tag_index_{};
    std::array<Frame, 2> state_;
    std::optional<VolumeExchange> volume_;
    Trial move_{};
    BigInt batch_accepts_ = 0;
    BigInt attempts_ = 0;
    BigInt accepts_ = 0;
    std::optional<Trial> last_;
    std::optional<std::array<std::uint64_t, 2>> published_;

    void validate_components() const override;
    void prepare_sampling_(Runtime& runtime, Frame& frame) override;
    bool advance_step_(Runtime& runtime, Frame& frame, BigInt step) override;
    void score();
};
} // namespace ATV::cpu::mc
