/// @file cpu/potentials/bond_harmonic.cpp
/// @brief CPU BondHarmonic — V = K(r − r₀)² implementation.

#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/device/team.h"
#include "internal/local_partner.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ATV::cpu
{

BondHarmonic::BondHarmonic(std::vector<double> K, std::vector<double> r0) : K_(std::move(K)), r0_(std::move(r0))
{
    if (K_.size() != r0_.size())
        throw std::invalid_argument("BondHarmonic: K and r0 must have the same length");
}

void BondHarmonic::build(const BuildContext& ctx)
{
    cache_.flat.reserve(std::size_t{3} * ctx.frame.capacity() * ctx.frame.meta.get(kBondPerAtom));
    // Chunk accumulators are sized to the full backing-store capacity
    // (`nmax`); only the live `[0, n_force)` rows are touched per step (a
    // partner row may be a ghost, so the range must span owners + ghosts).
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void BondHarmonic::compute(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const auto num_bond = f.span(kAtom_num_bond);
    const auto bond_atom = f.span(kAtom_bond_atom);
    const auto bond_type = f.span(kAtom_bond_type);

    // Single source of truth for owned/ghost counts + bounded tag→local
    // resolution. `n_local` = owners to iterate; `n_force` = owners + ghosts,
    // the extent the chunk force buffers and the reduction touch (NOT
    // `Frame::n_total()`, which is the global atom count in multi-rank).
    // `resolve()` returns -1 for any tag that is absent or maps outside
    // `[0, n_force)`; incomplete topology fails collectively before evaluation.
    const md::ResolveView rv(ctx);
    const int nlocal = rv.n_local();

    // Tuple cache: tag→local hash resolution happens only when row
    // indices may have moved (migration / halo full rebuild), not every
    // step. Layout: {i, j, type} per bond.
    std::string_view issue;
    int invalid_type = 0;
    const bool rebuild = cache_.stale(ctx);
    if (rebuild)
    {
        const auto slots = f.meta.get(kBondPerAtom);
        const auto resolve = internal::local_partner(ctx, rv);
        cache_.flat.clear();
        cache_.dropped_at_build = 0;
        for (int i = 0; i < nlocal; ++i)
        {
            const int nb = num_bond[i];
            if (nb < 0 || nb > slots)
            {
                issue = "num_bond must lie between zero and bond_per_atom";
                break;
            }
            for (int m = 0; m < nb; ++m)
            {
                const int type = bond_type(i, m);
                if (type < 0 || static_cast<std::size_t>(type) >= K_.size())
                {
                    invalid_type = 1;
                    continue;
                }
                const int j = resolve(bond_atom(i, m));
                if (j < 0)
                {
                    ++cache_.dropped_at_build;
                    continue;
                }
                cache_.flat.push_back(i);
                cache_.flat.push_back(j);
                cache_.flat.push_back(type);
            }
        }
    }
#ifdef ATV_HAS_MPI
    // A peer may be rebuilding even when our own cache is current.
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &invalid_type, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (invalid_type)
    {
        cache_.clear();
        throw std::invalid_argument("BondHarmonic: supply K and r0 for every raw bond type "
                                    "(0 <= type < K.size())");
    }
    cache_.require_complete(ctx, "BondHarmonic", issue);
    if (rebuild)
    {
        cache_.mark_built(ctx);
    }
    const int n_tuples = static_cast<int>(cache_.flat.size()) / 3;
    if (n_tuples == 0)
        return;
    const int* __restrict tup = cache_.flat.data();

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    // Open this launch's chunks of the Runtime's accumulators once, before
    // the parallel region (see md::ForcePass).
    md::ForcePass forces(ctx);
    const bool do_virial = ctx.stress_requested;

    // Every nonzero lattice translation spans at least one face height.
    // Stay below half the shortest height to leave room for roundoff.
    const double interior = 0.49 * std::min({f.box.face_height(0), f.box.face_height(1), f.box.face_height(2)});

    // Stiff bonds contribute significantly to the stress tensor. Each chunk
    // keeps its own energy and virial and stores them once; ForcePass sums
    // the chunks in order (deterministic for a given thread count).
    forces.for_each_chunk(
        n_tuples, rv.n_force(), md::ForcePass::kMinTermsPerThread,
        [&](int begin, int end) {
            // Owners are ordered by row. Partners can be anywhere, including
            // across a chunk boundary or in the ghost shell.
            if (begin == end || !ctx.forces_requested)
                return std::pair{0, 0};
            int lo = tup[3 * std::ptrdiff_t{begin}];
            int hi = tup[3 * (std::ptrdiff_t{end} - 1)];
            for (int t = begin; t < end; ++t)
            {
                lo = std::min(lo, tup[3 * t + 1]);
                hi = std::max(hi, tup[3 * t + 1]);
            }
            return std::pair{lo, hi + 1};
        },
        [&](int c, int t_begin, int t_end, md::ForceRows tf) {
            double energy_total = 0;
            md::Voigt6 vir_local;

            // Hot loop over pre-resolved tuples (Newton-bond-ON: each bond is
            // owned by its first endpoint, stored once). Partner `j` may be
            // an owner or a ghost; ghost force halves ship home via CommBrick.
            for (int t = t_begin; t < t_end; ++t)
            {
                const int i = tup[3 * t + 0];
                const int j = tup[3 * t + 1];
                const int type = tup[3 * t + 2];

                double dx = x_ptr[i] - x_ptr[j];
                double dy = y_ptr[i] - y_ptr[j];
                double dz = z_ptr[i] - z_ptr[j];
                double rsq = dx * dx + dy * dy + dz * dz;
                if (!(rsq < interior * interior))
                {
                    f.box.min_image(dx, dy, dz);
                    rsq = dx * dx + dy * dy + dz * dz;
                }
                const double k = K_[type];
                double fpair = 0.0;
                if (r0_[type] == 0)
                {
                    // The Cartesian gradient exists even at coincidence.
                    energy_total += k * rsq;
                    fpair = -2 * k;
                }
                else
                {
                    const double r = std::sqrt(rsq);
                    const double dr = r - r0_[type];
                    energy_total += k * dr * dr;
                    // The force is zero when the direction is undefined.
                    fpair = r > 0 ? -2 * k * dr / r : 0;
                }
                const double fx_val = fpair * dx;
                const double fy_val = fpair * dy;
                const double fz_val = fpair * dz;

                if (ctx.forces_requested)
                {
                    tf.fx[i] += fx_val;
                    tf.fx[j] -= fx_val;
                    tf.fy[i] += fy_val;
                    tf.fy[j] -= fy_val;
                    tf.fz[i] += fz_val;
                    tf.fz[j] -= fz_val;
                }

                if (do_virial)
                    vir_local.add_pair(dx, dy, dz, fx_val, fy_val, fz_val);
            }
            forces.store(c, energy_total, vir_local);
        });
    const double energy_total = forces.energy();
    const md::Voigt6 vir = forces.virial();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyBond) += energy_total;
    if (ctx.stress_requested)
        vir.flush_to(f.meta.get(kStress));
}

void BondHarmonic::destroy(const DestroyContext& /*ctx*/)
{
    cache_.clear();
    // Owned-tuple cache is owned by the cpu::Bond base; nothing to clear here.
}

} // namespace ATV::cpu
