/// @file cpu/multiscale/nuclear_site_engine.cpp
#include "atomiverse/cpu/multiscale/nuclear_site_engine.h"

#include <algorithm>
#include <cmath>
#include <omp.h>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu {

void NuclearSiteEngine::set_site_self_energy(bool enabled) {
    if (enabled)
        throw std::invalid_argument(
            "NuclearSiteEngine only computes cross interactions");
}

std::vector<EmbeddingSite>&
NuclearSiteEngine::embedding_sites(std::size_t capacity) {
    sites_.reserve(capacity);
    forces_.reserve(capacity);
    return sites_;
}

void NuclearSiteEngine::prepare(const BuildContext& ctx) {
    threads_ = omp_get_max_threads();
    partial_.resize(threads_ * ctx.frame.nlocal());
}

void NuclearSiteEngine::evaluate(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    const auto species = f.span(kAtom_atomic_number);
    const int n = f.nlocal();
    const bool forces = ctx.forces_requested;
    const int workers = std::min<std::size_t>(
        threads_, std::max<std::size_t>(1, sites_.size()));
    if (forces) {
        forces_.resize(sites_.size());
        std::fill_n(partial_.begin(), workers * n, EmbeddingForce{});
    }
    constexpr double k = units::kHartreeInEv * units::kBohrInAngstrom;
    double energy = 0;
    bool invalid = false;
    // Each worker owns complete sites and a private slice of nuclear forces.
#pragma omp parallel for schedule(static)                                      \
    num_threads(workers) if (workers > 1) reduction(+ : energy)                \
    reduction(|| : invalid)
    for (std::size_t j = 0; j < sites_.size(); ++j) {
        const auto& site = sites_[j];
        auto* local = partial_.data() + omp_get_thread_num() * n;
        EmbeddingForce reaction{};
        for (int i = 0; i < n; ++i) {
            const double dx = x[i] - site.x, dy = y[i] - site.y,
                         dz = z[i] - site.z;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!(r2 > 0) || !std::isfinite(r2)) {
                invalid = true;
                continue;
            }
            const double inv = 1 / std::sqrt(r2);
            const double pair = k * site.q * species[i] * inv;
            energy += pair;
            if (forces) {
                const double scale = pair * inv * inv;
                local[i].fx += scale * dx;
                local[i].fy += scale * dy;
                local[i].fz += scale * dz;
                reaction.fx -= scale * dx;
                reaction.fy -= scale * dy;
                reaction.fz -= scale * dz;
            }
        }
        if (forces)
            forces_[j] = reaction;
    }
    if (invalid || !std::isfinite(energy))
        throw std::invalid_argument(
            "NuclearSiteEngine requires finite charges and positive finite "
            "nuclear-site distances");
    f.meta.get(kEnergy) = energy;
    if (!forces)
        return;
    auto fx = f.span(kAtom_fx);
    auto fy = f.span(kAtom_fy);
    auto fz = f.span(kAtom_fz);
    for (int t = 0; t < workers; ++t)
        for (int i = 0; i < n; ++i) {
            const auto& a = partial_[t * n + i];
            fx[i] += a.fx;
            fy[i] += a.fy;
            fz[i] += a.fz;
        }
}
} // namespace ATV::cpu
