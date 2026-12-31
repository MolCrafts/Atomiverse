/// @file cpu/montecarlo/internal/gibbs_volume.h
#pragma once

#include "atomiverse/core/random.h"
#include "atomiverse/cpu/component/mover.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

#include <cmath>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace ATV::cpu::mc::internal
{
/// Joint proposal only. The Gibbs driver snapshots both Frames before launch
/// and reserves the Box transaction for the current population of the first.
class GibbsVolumeMove final : public Mover
{
  public:
    GibbsVolumeMove(Frame& second, std::optional<double>& delta_volume, double dv_max)
        : second_(second), delta_volume_(delta_volume), dv_max_(dv_max)
    {
        if (!(dv_max > 0) || !std::isfinite(dv_max))
            throw std::invalid_argument("Gibbs requires finite positive dv_max in run volume units");
    }

    [[nodiscard]] std::string name() const override { return "gibbs_volume"; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }

    void launch(const LaunchContext& ctx) override
    {
        if (ctx.step < 0)
            return;

        auto& proposal = *ctx.runtime.mc.proposal;
        const double delta = (2 * random::UniformReal{}(*ctx.runtime.mc.rng) - 1) * dv_max_;
        delta_volume_ = delta;
        const double a = ctx.frame.box.volume();
        const double b = second_.box.volume();
        const double total = a + b;
        double next_a = a + delta;
        double next_b = b - delta;
        if (!(next_a > 0 && next_b > 0) || !std::isfinite(next_a) || !std::isfinite(next_b))
        {
            proposal.begin(Transaction::Verb::None, ctx.frame);
            return;
        }
        // Derive the larger volume by subtraction to retain the smaller one's precision.
        if (next_a < next_b)
        {
            next_b = total - next_a;
        }
        else
        {
            next_a = total - next_b;
        }

        // Panagiotopoulos, Mol. Phys. 61, 813 (1987). Uniform dV has equal
        // forward and reverse density. Each free atom adds one factor V'/V.
        proposal.begin(Transaction::Verb::Box, ctx.frame);
        const double first = rescale(ctx.frame, a, next_a);
        const double second = rescale(second_, b, next_b);
        proposal.set_log_proposal_ratio(first + second);
    }

  private:
    static double rescale(Frame& frame, double volume, double next)
    {
        const double ratio = next / volume;
        const double scale =
            (ratio > 0 && std::isfinite(ratio)) ? std::cbrt(ratio) : std::cbrt(next) / std::cbrt(volume);
        frame.box.scale_isotropic(scale);
        auto x = frame.span(kAtom_x);
        auto y = frame.span(kAtom_y);
        auto z = frame.span(kAtom_z);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            x[i] = static_cast<StorageReal>(x[i] * scale);
            y[i] = static_cast<StorageReal>(y[i] * scale);
            z[i] = static_cast<StorageReal>(z[i] * scale);
        }
        const double change = next - volume;
        return frame.nlocal() *
               (std::abs(change) < 0.5 * volume ? std::log1p(change / volume) : std::log(next) - std::log(volume));
    }

    Frame& second_;
    std::optional<double>& delta_volume_;
    double dv_max_;
};
} // namespace ATV::cpu::mc::internal
