/// @file cpu/multiscale/nuclear_site_evaluator.cpp
#include "atomiverse/cpu/multiscale/nuclear_site_evaluator.h"

#include <algorithm>
#include <cmath>
#include <omp.h>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu
{

void NuclearSiteEvaluator::set_site_self_energy(bool enabled)
{
    if (enabled)
        throw std::invalid_argument("NuclearSiteEvaluator only computes cross interactions");
}

std::vector<EmbeddingSite>& NuclearSiteEvaluator::embedding_sites(std::size_t capacity)
{
    sites_.reserve(capacity);
    forces_.reserve(capacity);
    return sites_;
}

void NuclearSiteEvaluator::prepare(const BuildContext& ctx)
{
    threads_ = omp_get_max_threads();
    partial_.resize(static_cast<std::size_t>(threads_) * ctx.frame.nlocal());
}

void NuclearSiteEvaluator::evaluate(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    const int* species = f.span(kAtom_atomic_number);
    const int n = f.nlocal();
    const bool forces = ctx.forces_requested;
    using Batch = xsimd::batch<double>;
    constexpr auto width = Batch::size;
    const auto batches = (sites_.size() + width - 1) / width;
    const auto workers = static_cast<int>(std::min<std::size_t>(threads_, std::max<std::size_t>(1, batches)));
    if (forces)
    {
        forces_.resize(sites_.size());
        std::fill_n(partial_.begin(), static_cast<std::size_t>(workers) * n, EmbeddingForce{});
    }
    constexpr double k = units::kHartreeInEv * units::kBohrInAngstrom;
    double energy = 0;
    bool invalid = false;
    // Each worker owns complete sites and a private slice of nuclear forces.
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1) reduction(+ : energy)                  \
    reduction(|| : invalid)
    for (std::size_t b = 0; b < batches; ++b)
    {
        const auto first = b * width;
        const auto count = std::min(width, sites_.size() - first);
        double sx[width];
        double sy[width];
        double sz[width];
        double q[width];
        for (std::size_t lane = 0; lane < width; ++lane)
        {
            // Pad with a real position so distance checks remain valid.
            const auto& site = sites_[first + (lane < count ? lane : 0)];
            sx[lane] = site.x;
            sy[lane] = site.y;
            sz[lane] = site.z;
            q[lane] = lane < count ? k * site.q : 0.;
        }
        const auto X = Batch::load_unaligned(sx);
        const auto Y = Batch::load_unaligned(sy);
        const auto Z = Batch::load_unaligned(sz);
        const auto charge = Batch::load_unaligned(q);
        auto* local = partial_.data() + static_cast<std::size_t>(omp_get_thread_num()) * n;
        Batch sum(0.);
        Batch rx(0.);
        Batch ry(0.);
        Batch rz(0.);
        for (int i = 0; i < n; ++i)
        {
            const auto dx = Batch(x[i]) - X;
            const auto dy = Batch(y[i]) - Y;
            const auto dz = Batch(z[i]) - Z;
            const auto r2 = dx * dx + dy * dy + dz * dz;
            if (!xsimd::all((r2 > Batch(0.)) & xsimd::isfinite(r2)))
            {
                invalid = true;
                continue;
            }
            const auto inv = Batch(1.) / xsimd::sqrt(r2);
            const auto pair = charge * Batch(species[i]) * inv;
            sum += pair;
            if (forces)
            {
                const auto scale = pair * inv * inv;
                const auto ax = scale * dx;
                const auto ay = scale * dy;
                const auto az = scale * dz;
                local[i].fx += xsimd::reduce_add(ax);
                local[i].fy += xsimd::reduce_add(ay);
                local[i].fz += xsimd::reduce_add(az);
                rx -= ax;
                ry -= ay;
                rz -= az;
            }
        }
        energy += xsimd::reduce_add(sum);
        if (forces)
        {
            rx.store_unaligned(sx);
            ry.store_unaligned(sy);
            rz.store_unaligned(sz);
            for (std::size_t lane = 0; lane < count; ++lane)
                forces_[first + lane] = {sx[lane], sy[lane], sz[lane]};
        }
    }
    if (invalid || !std::isfinite(energy))
    {
        throw std::invalid_argument("NuclearSiteEvaluator requires finite charges and positive finite "
                                    "nuclear-site distances");
    }
    f.meta.get(kEnergy) = energy;
    auto charge = f.span(kAtom_charge);
    for (int i = 0; i < n; ++i)
        charge[i] = static_cast<StorageReal>(species[i]);
    if (!forces)
        return;
    auto fx = f.span(kAtom_fx);
    auto fy = f.span(kAtom_fy);
    auto fz = f.span(kAtom_fz);
    for (int t = 0; t < workers; ++t)
    {
        for (int i = 0; i < n; ++i)
        {
            const auto& a = partial_[static_cast<std::size_t>(t) * n + i];
            fx[i] += a.fx;
            fy[i] += a.fy;
            fz[i] += a.fz;
        }
    }
}
} // namespace ATV::cpu
