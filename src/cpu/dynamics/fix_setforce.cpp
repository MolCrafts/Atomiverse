// LAMMPS stable_22Jul2025 fix_setforce.cpp, constant post_force path.
#include "atomiverse/cpu/dynamics/fix_setforce.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::md {
FixSetForce::FixSetForce(std::optional<double> fx, std::optional<double> fy,
                         std::optional<double> fz, std::optional<int> type_id)
    : force_{fx, fy, fz}, type_id_(type_id) {
    for (auto axis : force_)
        if (axis && !std::isfinite(*axis))
            throw std::invalid_argument(
                "FixSetForce: supply finite forces or None");
    if (type_id && *type_id <= 0)
        throw std::invalid_argument("FixSetForce: supply a positive type_id");
}

void FixSetForce::build(const BuildContext& ctx) {
    if (ctx.runtime.mpi_size != 1 || ctx.runtime.md.respa)
        throw std::runtime_error("FixSetForce: use single-rank Verlet");
    if (!type_id_)
        return;
    if (!ctx.frame.has("atoms", "type"))
        throw std::invalid_argument("FixSetForce: supply atoms.type_id");
    const auto types = ctx.frame.span(kAtom_type);
    for (int i = 0, n = owned_count(ctx); i < n; ++i)
        if (types[i] <= 0)
            throw std::invalid_argument(
                "FixSetForce: supply positive atoms.type_id values");
}

void FixSetForce::launch(const LaunchContext& ctx) {
    if (!ctx.forces_requested)
        return;
    const int n = owned_count(ctx);
    AccReal* __restrict fx = ctx.frame.span(kAtom_fx);
    AccReal* __restrict fy = ctx.frame.span(kAtom_fy);
    AccReal* __restrict fz = ctx.frame.span(kAtom_fz);
    [[maybe_unused]] const int team = device::team_for(n, 4096);
    auto apply = [&]<int Mask>(auto selected) {
        double x = 0, y = 0, z = 0;
#pragma omp parallel for schedule(static)                                      \
    num_threads(team) if (parallel : team > 1) reduction(+ : x, y, z)
        for (int i = 0; i < n; ++i) {
            if (!selected(i))
                continue;
            x += fx[i];
            y += fy[i];
            z += fz[i];
            if constexpr (Mask & 1)
                fx[i] = *force_[0];
            if constexpr (Mask & 2)
                fy[i] = *force_[1];
            if constexpr (Mask & 4)
                fz[i] = *force_[2];
        }
        original_ = {x, y, z};
    };
    const int mask = int(force_[0].has_value())
                     | (int(force_[1].has_value()) << 1)
                     | (int(force_[2].has_value()) << 2);
    auto dispatch = [&](auto selected) {
        switch (mask) {
        case 0:
            return apply.template operator()<0>(selected);
        case 1:
            return apply.template operator()<1>(selected);
        case 2:
            return apply.template operator()<2>(selected);
        case 3:
            return apply.template operator()<3>(selected);
        case 4:
            return apply.template operator()<4>(selected);
        case 5:
            return apply.template operator()<5>(selected);
        case 6:
            return apply.template operator()<6>(selected);
        case 7:
            return apply.template operator()<7>(selected);
        }
    };
    if (type_id_) {
        const int* types = ctx.frame.span(kAtom_type);
        dispatch([types, id = *type_id_](int i) { return types[i] == id; });
    } else
        dispatch([](int) { return true; });
}
} // namespace ATV::cpu::md
