#include "atomiverse/cpu/potentials/pair_lj_expand.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/pair_kernel.h"

namespace ATV::cpu {
namespace {

template <bool displaced>
struct ExpandKernel {
    potentials::LJKernel lj;
    double delta;

    bool singular_at_zero(int) const { return true; }
    double cutoff_sq() const { return lj.cutoff_sq; }
    int row(int) const { return 0; }

    md::PairTermX operator()(int, const md::PairSite& p,
                             const md::PairChunk&) const {
        if constexpr (!displaced) {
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
        const double f = c.fpair * (s / r);
        return {f, c.energy, 0, f};
    }
};

} // namespace

PairLJExpand::PairLJExpand(double epsilon, double sigma, double delta,
                           double cutoff, bool energy_shift)
    : Pair(cutoff + delta), epsilon_(epsilon), sigma_sq_(sigma * sigma),
      delta_(delta) {
    if (!(epsilon > 0 && sigma > 0 && cutoff > 0 && cutoff_ > 0)
        || !std::isfinite(epsilon) || !std::isfinite(sigma_sq_)
        || !std::isfinite(cutoff) || !std::isfinite(cutoff_ * cutoff_))
        throw std::invalid_argument(
            "PairLJExpand requires finite positive epsilon, sigma, cutoff and "
            "cutoff + delta");
    if (energy_shift) {
        // LAMMPS 20250722 PairLJExpand::init_one uses the physical radius.
        const potentials::LJKernel lj{epsilon_, sigma_sq_, cutoff_ * cutoff_,
                                      0};
        shift_ = lj.raw(lj.cutoff_sq, 0., 0.).energy;
    }
}

void PairLJExpand::compute(const LaunchContext& ctx) {
    const potentials::LJKernel lj{epsilon_, sigma_sq_, cutoff_ * cutoff_,
                                  shift_};
    const auto sums =
        delta_ == 0
            ? loop_.run(ctx, ExpandKernel<false>{lj, delta_}, "PairLJExpand")
            : loop_.run(ctx, ExpandKernel<true>{lj, delta_}, "PairLJExpand");
    if (sums.extra != 0)
        throw std::runtime_error("PairLJExpand: singular pair at r = delta");
    sums.flush_to(ctx);
}

} // namespace ATV::cpu
