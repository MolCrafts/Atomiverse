#include "atomiverse/cpu/potentials/bond_nonlinear.h"
#include "internal/radial_bonds.h"

#include <algorithm>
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

void BondNonlinear::build(const BuildContext& ctx)
{
    internal::reserve_bonds(ctx, cache_);
    if (!multi_rank_dd(ctx.runtime))
    {
        const std::size_t rows = ctx.frame.capacity();
        const std::size_t entries = rows * ctx.frame.meta.get(kBondPerAtom);
        tags_.reserve(rows);
        counts_.reserve(rows);
        partners_.reserve(entries);
        types_.reserve(entries);
    }
}

void BondNonlinear::compute(const LaunchContext& ctx)
{
    // Compare the owned columns in storage order instead of gathering a tag per
    // tuple. Equal tags fix the row mapping, and equal counts, partners and types
    // reproduce the same ordered tuples. A change in padding only costs a rebuild.
    const auto& frame = ctx.frame;
    const std::size_t n = frame.nlocal();
    std::size_t save_entries = 0;
    if (cache_.stale(ctx))
    {
        const auto slots = frame.meta.get(kBondPerAtom);
        if (n && slots > 0 && !multi_rank_dd(ctx.runtime) && frame.meta.get(kTagIndex).size() == n &&
            n <= tags_.capacity() && n <= counts_.capacity() && slots == frame.span(kAtom_bond_atom).cols() &&
            slots == frame.span(kAtom_bond_type).cols())
        {
            const std::size_t entries = n * slots;
            if (tags_.size() == n && partners_.size() == entries &&
                std::equal(tags_.begin(), tags_.end(), frame.span(kAtom_tag).data()) &&
                std::equal(counts_.begin(), counts_.end(), frame.span(kAtom_num_bond).data()) &&
                std::equal(partners_.begin(), partners_.end(), frame.span(kAtom_bond_atom).data()) &&
                std::equal(types_.begin(), types_.end(), frame.span(kAtom_bond_type).data()))
            {
                cache_.mark_built(ctx);
            }
            else if (entries <= partners_.capacity() && entries <= types_.capacity())
            {
                save_entries = entries;
            }
        }
        // Invalidate before resolution, which may throw with a partial tuple list.
        if (cache_.stale(ctx))
            tags_.clear();
    }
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
    if (save_entries && !cache_.flat.empty() && cache_.rows <= frame.nlocal())
    {
        const auto* counts = frame.span(kAtom_num_bond).data();
        const auto* partners = frame.span(kAtom_bond_atom).data();
        const auto* types = frame.span(kAtom_bond_type).data();
        const auto* tags = frame.span(kAtom_tag).data();
        counts_.assign(counts, counts + n);
        partners_.assign(partners, partners + save_entries);
        types_.assign(types, types + save_entries);
        tags_.assign(tags, tags + n);
    }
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
    // Keep the candidate tuples and their owned input columns. No Frame binding
    // survives teardown, even if the next run uses the same Frame object.
    md::BondedTupleCache unbound;
    unbound.flat.swap(cache_.flat);
    unbound.rows = cache_.rows;
    cache_ = std::move(unbound);
}
} // namespace ATV::cpu
