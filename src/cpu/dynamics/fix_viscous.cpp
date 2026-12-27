// LAMMPS stable_22Jul2025, src/fix_viscous.cpp, FixViscous::post_force.
#include "atomiverse/cpu/dynamics/fix_viscous.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"

namespace ATV::cpu::md {

FixViscous::FixViscous(double gamma, const std::map<int, double>& scales)
    : gamma_(gamma) {
    if (!std::isfinite(gamma))
        throw std::invalid_argument("FixViscous: supply finite gamma");
    // Bound the dense table to 32 KiB even for sparse external type IDs.
    for (auto [type, factor] : scales) {
        const double coefficient = gamma * factor;
        if (type <= 0 || !std::isfinite(factor) || !std::isfinite(coefficient))
            throw std::invalid_argument(
                "FixViscous: use positive type IDs, finite scales and finite "
                "scaled gamma");
        if (type < 4096) {
            dense_.resize(type + 1, gamma);
            dense_[type] = coefficient;
        } else {
            sparse_.emplace_back(type, coefficient);
        }
    }
}

void FixViscous::build(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    if (!f.has("atoms", "type"))
        throw std::invalid_argument(
            "FixViscous: supply atoms.type_id (kAtom_type)");
    if (!f.has("atoms", "vx") || !f.has("atoms", "vy") || !f.has("atoms", "vz"))
        throw std::invalid_argument(
            "FixViscous: supply atoms.vx, vy and vz in run units");
    const auto types = f.span(kAtom_type);
    for (int i = 0; i < owned_count(ctx); ++i)
        if (types[i] <= 0)
            throw std::invalid_argument(
                "FixViscous: supply positive atoms.type_id values");
}

void FixViscous::launch(const LaunchContext& ctx) {
    if (!ctx.forces_requested)
        return;
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const StorageReal* __restrict vx = f.span(kAtom_vx);
    const StorageReal* __restrict vy = f.span(kAtom_vy);
    const StorageReal* __restrict vz = f.span(kAtom_vz);
    AccReal* __restrict fx = f.span(kAtom_fx);
    AccReal* __restrict fy = f.span(kAtom_fy);
    AccReal* __restrict fz = f.span(kAtom_fz);
    [[maybe_unused]] const int team = device::team_for(n, 4096);
    const auto apply = [&](auto coefficient) {
#pragma omp parallel for simd schedule(static)                                 \
    num_threads(team) if (parallel : team > 1)
        for (int i = 0; i < n; ++i) {
            const double g = coefficient(i);
            fx[i] -= g * vx[i];
            fy[i] -= g * vy[i];
            fz[i] -= g * vz[i];
        }
    };
    if (dense_.empty() && sparse_.empty()) {
        apply([&](int) { return gamma_; });
        return;
    }
    const int* types = f.span(kAtom_type);
    const double* table = dense_.data();
    const int size = static_cast<int>(dense_.size());
    if (sparse_.empty()) {
        apply(
            [&](int i) { return types[i] < size ? table[types[i]] : gamma_; });
    } else {
        apply([&](int i) {
            const int type = types[i];
            if (type < size)
                return table[type];
            auto it = std::ranges::lower_bound(sparse_, type, {},
                                               &std::pair<int, double>::first);
            return it != sparse_.end() && it->first == type ? it->second
                                                            : gamma_;
        });
    }
}

} // namespace ATV::cpu::md
