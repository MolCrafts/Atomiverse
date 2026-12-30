#include "atomiverse/cpu/potentials/bond_nonlinear.h"
#include "internal/radial_bonds.h"

#include <atomic>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
BondNonlinear::BondNonlinear(std::vector<double> epsilon, std::vector<double> r0, std::vector<double> lambda)
    : epsilon_(std::move(epsilon)), r0_(std::move(r0)), lambda_(std::move(lambda))
{
    if (epsilon_.empty() || epsilon_.size() != r0_.size() || epsilon_.size() != lambda_.size())
        throw std::invalid_argument("BondNonlinear: supply matching nonempty epsilon, r0 and lambda tables");
    lambda_sq_.reserve(lambda_.size());
    for (std::size_t t = 0; t < lambda_.size(); ++t)
    {
        const double square = lambda_[t] * lambda_[t];
        if (!std::isfinite(epsilon_[t]) || !std::isfinite(r0_[t]) || r0_[t] < 0 || lambda_[t] <= 0 ||
            !std::isfinite(square) || square == 0)
        {
            throw std::invalid_argument("BondNonlinear: use finite epsilon, finite nonnegative r0 and positive lambda "
                                        "with a finite nonzero square");
        }
        lambda_sq_.push_back(square);
    }
}

void BondNonlinear::build(const BuildContext& ctx) { internal::reserve_bonds(ctx, cache_); }

void BondNonlinear::compute(const LaunchContext& ctx)
{
    const bool gradient = ctx.forces_requested || ctx.stress_requested;
    std::atomic<bool> invalid{false};
    internal::radial_bonds(ctx, cache_, epsilon_.size(), "BondNonlinear", [&](int type, double rsq) {
        const double r = std::sqrt(rsq);
        const double s = r - r0_[type];
        if (s == 0 && r > 0) // Even a representable λ² can have an overflowing reciprocal.
            return std::pair{0., 0.};
        // Factoring q keeps an exact pole at s = ±λ even with fused arithmetic.
        const double q = (lambda_[type] - s) * (lambda_[type] + s);
        if (r > 0 && q != 0 && std::isfinite(q))
        {
            const double inv = 1 / q;
            const double p = epsilon_[type] * s * inv;
            const double energy = p * s;
            const double g = gradient ? -2 * p * (lambda_sq_[type] * inv) / r : 0;
            if (std::isfinite(energy) && std::isfinite(g))
                return std::pair{energy, g};
        }
        invalid.store(true, std::memory_order_relaxed);
        return std::pair{0., 0.};
    });
    // Even ranks with no local bonds participate after the force team joins.
    int bad = static_cast<int>(invalid.load(std::memory_order_relaxed));
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (bad)
    {
        throw std::runtime_error("BondNonlinear: use positive finite distances away from |r - r0| = lambda "
                                 "and coefficients giving finite energy and force");
    }
}

void BondNonlinear::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
