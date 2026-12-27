#pragma once

#include <span>

#include "atomiverse/cuda/driver/driver.cuh"

namespace ATV::cuda {
/// @brief Both the neighbor refresh and the score belong to the trial.
template <>
struct PhaseTraits<sampling::Phase> {
    static constexpr auto eval_phase = sampling::Phase::energy;
    static constexpr auto neighbor_phase = sampling::Phase::energy;
    static constexpr auto end_phase = sampling::Phase::end_of_step;
};

namespace mc {
namespace internal {
struct Transaction;
struct Trial {
    int row; // -1 means an empty proposal
    double displacement[3], uniform;
};
} // namespace internal

/// @brief Uniform single-atom displacement in a cube.
class TranslateMove : public Component {
  public:
    /// @brief Construct a translation proposal.
    /// @param delta Positive half-width in run length units.
    explicit TranslateMove(double delta);
    /// @brief Identify the move.
    /// @return Component name.
    std::string name() const override { return "translate"; }
    /// @brief Enqueue a proposal and save the touched row.
    /// @param ctx Resident frame and stream.
    void launch(const LaunchContext& ctx) final;

  protected:
    /// @brief Optional prescribed proposals for a deterministic replay.
    /// @return One trial per attempt in this run, or empty for Philox.
    virtual std::span<const internal::Trial> trials() const { return {}; }

  private:
    friend class MC;
    double delta_;
    internal::Transaction* transaction_ = nullptr;
};

/// @brief Single-device canonical Metropolis sampling with shifted PairLJCut.
class MC final : public Driver<sampling::Phase> {
  public:
    /// @brief Construct a chain with a persistent Philox stream.
    /// @param temperature Positive run temperature (K or reduced).
    /// @param seed Random stream seed.
    MC(double temperature, std::uint64_t seed);
    ~MC() override;

    /// @brief Install the translation component.
    /// @param move Owned single-row proposer.
    /// @return This chain.
    template <class M>
    MC& set_mover(M&& move) {
        this->set_singular_at_owned_(std::forward<M>(move), mover_, "set_mover",
                                     sampling::Phase::propose, 0);
        return *this;
    }
    /// @brief Borrow a translation component for the lifetime of its binding.
    /// @param move Single-row proposer.
    /// @return This chain.
    MC& set_mover_ref(TranslateMove& move) {
        set_singular_at_ref_(move, mover_, "set_mover_ref",
                             sampling::Phase::propose, 0);
        return *this;
    }
    /// @brief Score the input and resolve a fixed number of proposals.
    /// @param frame Host state updated with the last accepted geometry and results.
    /// @param budget Nonnegative number of trials.
    /// @return Number of completed attempts.
    BigInt run(cpu::Frame& frame, BigInt budget);
    /// @brief Count all attempts across runs.
    /// @return Trial count.
    BigInt attempts() const { return attempts_; }
    /// @brief Count committed proposals across runs.
    /// @return Commit count.
    BigInt accepts() const { return accepts_; }
    /// @brief Last resolved potential energy.
    /// @return Energy in run units.
    double current_energy() const { return energy_; }
    /// @brief Candidate score before rollback, preserved across zero trials.
    /// @return Energy in run units or no value before the first attempt.
    std::optional<double> last_trial_energy() const { return candidate_; }
    /// @brief Fraction of committed trials.
    /// @return Zero before the first trial.
    double acceptance_ratio() const {
        return attempts_ ? double(accepts_) / attempts_ : 0.;
    }

  private:
    void validate_components() const override;
    void clear_singular_on_unfix_(std::string_view id) override {
        if (mover_ && *mover_ == id)
            mover_.reset();
    }
    std::optional<std::string> mover_;
    double temperature_;
    std::uint64_t seed_;
    BigInt attempts_ = 0, accepts_ = 0;
    std::optional<double> candidate_;
    double energy_ = 0;
    internal::Transaction* transaction_ = nullptr;
};
} // namespace mc
} // namespace ATV::cuda
