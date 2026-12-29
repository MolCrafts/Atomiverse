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
/// @brief Fixed-volume particle exchange between two independent periodic boxes.
///
/// Each box owns its evaluation plan. Evaluators must support changing populations,
/// including zero atoms, and have no persistent trial history.
class Gibbs final : private MC
{
  public:
    /// @brief Outcome of one direction draw. Empty donors leave the optional fields unset.
    struct Transfer
    {
        int donor;
        std::optional<TagInt> tag;
        std::optional<std::array<double, 3>> position; ///< Proposed Cartesian site [length].
        std::optional<double> delta_energy;            ///< Joint energy change [energy].
        std::optional<double> log_ratio;               ///< Unclipped log acceptance ratio.
        bool accepted = false;
    };

    /// @brief Start a random stream for both boxes.
    /// @param temperature Positive common temperature in run units.
    /// @param seed Seed for direction, victim, insertion and acceptance draws.
    Gibbs(double temperature, std::uint64_t seed);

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

    /// @brief Score both boxes and jointly accept or reject each transfer.
    /// Both Frames must leave room for the next tag, even for zero trials.
    /// The maximum TagInt is reserved (2^31 - 1 for smallbig, 2^63 - 1 for bigbig).
    /// After editing coordinates externally, use zero trials to refresh outputs.
    /// @param a First unbonded Frame, with explicit unique tags and positive masses.
    /// @param b Second Frame with matching columns, units and disjoint tags.
    /// @param n_trials Number of direction draws. Zero scores the starting pair.
    void run(Frame& a, Frame& b, BigInt n_trials);

    /// @return Number of direction draws, including empty donors, across all calls.
    [[nodiscard]] BigInt attempts() const { return attempts_; }
    /// @return Number of jointly accepted transfers across all calls.
    [[nodiscard]] BigInt accepts() const { return accepts_; }
    /// @return Last completed attempt, absent before the first draw.
    [[nodiscard]] const std::optional<Transfer>& last() const { return last_; }

  private:
    Evaluate& configurable(int box);
    [[nodiscard]] std::int64_t validate(const Frame& a, const Frame& b) const;

    std::array<Evaluate, 2> plans_;
    std::array<bool, 2> has_list_{};
    std::array<bool, 2> needs_tag_index_{};
    std::array<Frame, 2> state_;
    Transfer move_{};
    BigInt batch_accepts_ = 0;
    BigInt attempts_ = 0;
    BigInt accepts_ = 0;
    std::optional<Transfer> last_;
    std::optional<std::array<std::uint64_t, 2>> published_;

    void validate_components() const override;
    void prepare_sampling_(Runtime& runtime, Frame& frame) override;
    bool advance_step_(Runtime& runtime, Frame& frame, BigInt step) override;
    void score();
};
} // namespace ATV::cpu::mc
