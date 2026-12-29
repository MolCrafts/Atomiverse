#include "atomiverse/cpu/potentials/pair_lj_expand.h"

#include <cmath>
#include <stdexcept>

namespace ATV::cpu
{
namespace
{

template <bool displaced>
struct ExpandKernel
{
    potentials::LJKernel lj;
    double delta{};

    [[nodiscard]] bool singular_at_zero(int /*unused*/) const { return true; }
    [[nodiscard]] double cutoff_sq() const { return lj.cutoff_sq; }
    [[nodiscard]] int row(int /*unused*/) const { return 0; }

    md::PairTermX operator()(int /*unused*/, const md::PairSite& p, const md::PairChunk& /*unused*/) const
    {
        if constexpr (!displaced)
        {
            const auto c = lj.raw(p.r2, 0., 0.);
            return {c.fpair, c.energy, 0, c.fpair};
        }
        const double r = std::sqrt(p.r2);
        const double s = r - delta;
        // Reduce singularities through the walk's extra tally, then throw
        // outside the OpenMP team.
        if (s == 0)
            return {0, 0, 1, 0};
        const auto c = lj.raw(s * s, 0., 0.);
        // raw divides the radial force by s. Project along the physical
        // displacement, preserving the sign even inside the shifted core.
        const double f = c.fpair * s / r;
        return {f, c.energy, 0, f};
    }
};

} // namespace

PairLJExpand::PairLJExpand(double epsilon, double sigma, double delta, double cutoff, bool energy_shift)
    : cutoff_(cutoff + delta), delta_(delta), lj_{epsilon, sigma * sigma, cutoff_ * cutoff_, 0}
{
    if (!(epsilon > 0 && sigma > 0 && cutoff > 0 && cutoff_ > 0) || !std::isfinite(epsilon) ||
        !std::isfinite(lj_.sigma_sq) || !std::isfinite(cutoff) || !std::isfinite(lj_.cutoff_sq))
    {
        throw std::invalid_argument("PairLJExpand requires finite positive epsilon, sigma, cutoff and "
                                    "cutoff + delta");
    }
    if (energy_shift)
    {
        // The tail correction uses the physical radius.
        lj_.v_shift = lj_.raw(lj_.cutoff_sq, 0., 0.).energy;
    }
}

void PairLJExpand::launch(const LaunchContext& ctx)
{
    const auto sums = delta_ == 0 ? loop_.run(ctx, ExpandKernel<false>{lj_, delta_}, "PairLJExpand")
                                  : loop_.run(ctx, ExpandKernel<true>{lj_, delta_}, "PairLJExpand");
    if (sums.extra != 0)
        throw std::runtime_error("PairLJExpand: singular pair at r = delta");
    sums.flush_to(ctx);
}

} // namespace ATV::cpu
