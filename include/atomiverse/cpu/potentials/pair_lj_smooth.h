#pragma once

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV::cpu
{

/// @brief Lennard-Jones with a cubic radial force between two radii.
/// All pairs use the same coefficients and unit weights. There is no tail correction.
class PairLJSmooth final : public PairPotential
{
  public:
    /// @brief Set the interaction in run units. Equal radii give truncated LJ.
    /// @param epsilon Nonnegative well depth [energy].
    /// @param sigma Positive LJ length scale [length].
    /// @param inner Positive start of the smoothing shell [length].
    /// @param cutoff Outer radius, at least inner [length].
    /// @param energy_shift Subtract the energy at the outer radius inside the cutoff.
    PairLJSmooth(double epsilon, double sigma, double inner, double cutoff, bool energy_shift = false);

    /// @brief Identify the interaction.
    /// @return The pair style name.
    [[nodiscard]] std::string name() const override { return "lj/smooth"; }

    /// @brief Return the LJ well depth [energy].
    [[nodiscard]] double epsilon() const { return lj_.eps; }
    /// @brief Return the LJ length scale [length].
    [[nodiscard]] double sigma() const { return sigma_; }
    /// @brief Return the start of the smoothing shell [length].
    [[nodiscard]] double inner() const { return inner_; }
    /// @brief Return whether the energy is shifted to zero at the cutoff.
    [[nodiscard]] bool energy_shift() const { return energy_shift_; }

    /// @brief Reserve scratch space for the neighbor walk.
    /// @param ctx Build context with frame capacity.
    void build(const BuildContext& ctx) override { loop_.build(ctx); }

  private:
    template <bool Smooth>
    struct Kernel;

    void compute(const LaunchContext& ctx) override;

    potentials::LJKernel lj_;
    double sigma_;
    double inner_;
    bool energy_shift_;
    double inner_sq_;
    double inv_width_ = 0;
    double quadratic_ = 0;
    double cubic_ = 0;
    double shell_offset_ = 0;
    md::PairLoop loop_;
};

} // namespace ATV::cpu
