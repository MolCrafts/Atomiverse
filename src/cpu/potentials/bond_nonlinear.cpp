#include "atomiverse/cpu/potentials/bond_nonlinear.h"
#include "internal/radial_bonds.h"

#include <atomic>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
namespace
{
// A new evaluation may keep the same rows even when the halo has been rebuilt.
// Verify every tuple in owner order in O(atoms + bonds). A matching owned tag
// certifies the partner row under the same unique-tag contract as local_partner.
// Any difference, incomplete index or distributed layout needs full resolution.
bool matches_owned_bonds(const LaunchContext& ctx, const md::BondedTupleCache& cache)
{
    const auto& frame = ctx.frame;
    const int n = frame.nlocal();
    if (cache.flat.empty() || cache.rows > n || cache.dropped_at_build || multi_rank_dd(ctx.runtime) ||
        frame.meta.get(kTagIndex).size() != static_cast<std::size_t>(n))
        return false;

    const auto slots = frame.meta.get(kBondPerAtom);
    if (slots <= 0)
        return false;
    const auto counts = frame.span(kAtom_num_bond);
    const auto partners = frame.span(kAtom_bond_atom);
    const auto types = frame.span(kAtom_bond_type);
    const auto tags = frame.span(kAtom_tag);
    if (slots > partners.cols() || slots > types.cols())
        return false;

    std::size_t t = 0;
    for (int i = 0; i < n; ++i)
    {
        if (counts[i] < 0 || counts[i] > slots)
            return false;
        for (int m = 0; m < counts[i]; ++m, t += 3)
        {
            if (t == cache.flat.size() || cache.flat[t] != i || cache.flat[t + 2] != types(i, m) ||
                tags[cache.flat[t + 1]] != partners(i, m))
                return false;
        }
    }
    return t == cache.flat.size();
}
} // namespace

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
    if (cache_.stale(ctx) && matches_owned_bonds(ctx, cache_))
        cache_.mark_built(ctx);
    const bool gradient = ctx.forces_requested || ctx.stress_requested;
    std::atomic<bool> invalid{false};
    internal::radial_bonds(ctx, cache_, epsilon_.size(), "BondNonlinear", [&](auto type, auto rsq) {
        using T = decltype(rsq);
        auto coefficient = [&](const std::vector<double>& table) {
            if constexpr (std::is_same_v<T, double>)
            {
                return table[type];
            }
            else
            {
                return T::gather(table.data(), type);
            }
        };
        const T r = xsimd::sqrt(rsq);
        const T s = r - coefficient(r0_);
        const T limit = coefficient(lambda_);
        // Factoring q keeps an exact pole at s = ±λ even with fused arithmetic.
        const T q = (limit - s) * (limit + s);
        auto evaluate = [&] {
            const T inv = 1. / q;
            const T p = coefficient(epsilon_) * s * inv;
            const T g = gradient ? -2. * p * (coefficient(lambda_sq_) * inv) / r : T(0.);
            return std::pair{p * s, g};
        };
        if constexpr (std::is_same_v<T, double>)
        {
            if (s == 0 && r > 0) // Even a representable λ² can have an overflowing reciprocal.
                return std::pair{0., 0.};
            if (r > 0 && q != 0 && std::isfinite(q))
            {
                const auto result = evaluate();
                if (std::isfinite(result.first) && std::isfinite(result.second))
                    return result;
            }
            invalid.store(true, std::memory_order_relaxed);
            return std::pair{0., 0.};
        }
        else
        {
            // Retry exceptional lanes in scalar order before writing any force.
            std::optional<std::pair<T, T>> result;
            if (xsimd::all((r > 0.) & (q != 0.) & xsimd::isfinite(q)))
            {
                const auto values = evaluate();
                if (xsimd::all(xsimd::isfinite(values.first) & xsimd::isfinite(values.second)))
                    result = values;
            }
            return result;
        }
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

void BondNonlinear::destroy(const DestroyContext& /*ctx*/)
{
    // Keep only candidate tuples and their row bound. No Frame binding
    // survives teardown, even if the next run uses the same Frame object.
    md::BondedTupleCache unbound;
    unbound.flat.swap(cache_.flat);
    unbound.rows = cache_.rows;
    cache_ = std::move(unbound);
}
} // namespace ATV::cpu
