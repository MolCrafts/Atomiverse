#include "atomiverse/cpu/potentials/bond_nonlinear.h"
#include "atomiverse/cpu/frame/box_simd.h"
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

std::size_t BondNonlinear::revalidate_bonds(const LaunchContext& ctx)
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
    return save_entries;
}

void BondNonlinear::compute(const LaunchContext& ctx)
{
    const auto& frame = ctx.frame;
    const std::size_t n = frame.nlocal();
    const auto save_entries = revalidate_bonds(ctx);
    const bool gradient = ctx.forces_requested || ctx.stress_requested;
    std::atomic<bool> invalid{false};
    // Factoring q keeps an exact pole at s = ±λ even with fused arithmetic.
    const auto spring = [gradient](auto r, auto s, auto q, auto epsilon, auto square) {
        using T = decltype(r);
        const T inv = 1. / q;
        const T p = epsilon * s * inv;
        const T energy = p * s;
        const T g = gradient ? -2 * p * (square * inv) / r : T(0.);
        return std::pair{energy, g};
    };
    const auto scalar = [&](int type, double rsq) {
        const double r = std::sqrt(rsq);
        const double s = r - r0_[type];
        if (s == 0 && r > 0) // Even a representable λ² can have an overflowing reciprocal.
            return std::pair{0., 0.};
        const double q = (lambda_[type] - s) * (lambda_[type] + s);
        if (r > 0 && q != 0 && std::isfinite(q))
        {
            const auto result = spring(r, s, q, epsilon_[type], lambda_sq_[type]);
            if (std::isfinite(result.first) && std::isfinite(result.second))
                return result;
        }
        invalid.store(true, std::memory_order_relaxed);
        return std::pair{0., 0.};
    };
    const auto batches = [&](const int* tuples, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                             int begin, int end, md::ForceRows rows, double& energy, md::Voigt6& virial) {
        using B = xsimd::batch<double>;
        constexpr int width = B::size;
        if (!frame.box.is_orthorhombic() || end - begin < width)
            return begin;

        // Separate irregular reads, independent vector arithmetic and ordered
        // scatter. Eight vectors per column keep the temporary block in L1.
        constexpr int block = 8 * width;
        alignas(B) double dx[block];
        alignas(B) double dy[block];
        alignas(B) double dz[block];
        alignas(B) double rest[block];
        alignas(B) double limit[block];
        alignas(B) double square[block];
        alignas(B) double eps[block];
        B sum(0.);
        B stress[6] = {B(0.), B(0.), B(0.), B(0.), B(0.), B(0.)};
        while (end - begin >= width)
        {
            const int count = std::min(block, (end - begin) / width * width);
            const int* bonds = tuples + 3 * std::ptrdiff_t{begin};
            for (std::ptrdiff_t k = 0; k < count; ++k)
            {
                const int i = bonds[3 * k];
                const int j = bonds[3 * k + 1];
                const int type = bonds[3 * k + 2];
                dx[k] = static_cast<double>(x[i]) - x[j];
                dy[k] = static_cast<double>(y[i]) - y[j];
                dz[k] = static_cast<double>(z[i]) - z[j];
                rest[k] = r0_[type];
                limit[k] = lambda_[type];
                square[k] = lambda_sq_[type];
                eps[k] = epsilon_[type];
            }
            int done = 0;
            for (; done < count; done += width)
            {
                B bx = B::load_aligned(dx + done);
                B by = B::load_aligned(dy + done);
                B bz = B::load_aligned(dz + done);
                frame.box.min_image_batch(bx, by, bz);
                const B r = xsimd::sqrt(bx * bx + by * by + bz * bz);
                const B s = r - B::load_aligned(rest + done);
                const B length = B::load_aligned(limit + done);
                const B q = (length - s) * (length + s);
                // Leave exceptional lanes and their neighbours to the scalar law.
                if (!xsimd::all((r > 0.) & (q != 0.) & xsimd::isfinite(q)))
                    break;
                const auto [value, g] = spring(r, s, xsimd::select(s == 0., B(1.), q), B::load_aligned(eps + done),
                                               B::load_aligned(square + done));
                if (!xsimd::all(xsimd::isfinite(value) & xsimd::isfinite(g)))
                    break;
                sum += value;
                const B fx = g * bx;
                const B fy = g * by;
                const B fz = g * bz;
                stress[0] += bx * fx;
                stress[1] += by * fy;
                stress[2] += bz * fz;
                stress[3] += bx * fy;
                stress[4] += bx * fz;
                stress[5] += by * fz;
                fx.store_aligned(dx + done);
                fy.store_aligned(dy + done);
                fz.store_aligned(dz + done);
            }
            if (ctx.forces_requested)
            {
                for (std::ptrdiff_t k = 0; k < done; ++k)
                {
                    const int i = bonds[3 * k];
                    const int j = bonds[3 * k + 1];
                    rows.fx[i] += dx[k];
                    rows.fx[j] -= dx[k];
                    rows.fy[i] += dy[k];
                    rows.fy[j] -= dy[k];
                    rows.fz[i] += dz[k];
                    rows.fz[j] -= dz[k];
                }
            }
            begin += done;
            if (done != count)
                break;
        }
        // Lane reduction within each ordered chunk. Energy and virial use
        // the same 1e-8 relative reference tolerance as scalar tuples.
        energy = xsimd::reduce_add(sum);
        if (ctx.stress_requested)
        {
            for (int k = 0; k < 6; ++k)
                virial.v[k] = xsimd::reduce_add(stress[k]);
        }
        return begin;
    };
    internal::radial_bonds(ctx, cache_, epsilon_.size(), "BondNonlinear", scalar,
                           "supply a coefficient row for every zero-based bond type", batches);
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
