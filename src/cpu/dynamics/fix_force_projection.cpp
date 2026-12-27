// LAMMPS stable_22Jul2025: fix_lineforce.cpp and fix_planeforce.cpp, post_force.
#include "atomiverse/cpu/dynamics/fix_force_projection.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"

namespace ATV::cpu::md {
namespace {
std::array<double, 3> unit_direction(double x, double y, double z,
                                     std::optional<int> type) {
    if (type && *type <= 0)
        throw std::invalid_argument(
            "Force projection: supply a positive type_id");
    const double scale = std::max({std::abs(x), std::abs(y), std::abs(z)});
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)
        || scale == 0)
        throw std::invalid_argument(
            "Force projection: supply a finite nonzero direction");
    x /= scale;
    y /= scale;
    z /= scale;
    const double length = std::hypot(x, y, z);
    return {x / length, y / length, z / length};
}

void validate_types(const BuildContext& ctx) {
    if (!ctx.frame.has("atoms", "type"))
        throw std::invalid_argument(
            "Force projection: supply atoms.type_id (kAtom_type)");
    const auto types = ctx.frame.span(kAtom_type);
    for (int i = 0, n = owned_count(ctx); i < n; ++i)
        if (types[i] <= 0)
            throw std::invalid_argument(
                "Force projection: supply positive atoms.type_id values");
}

template <bool Plane>
void project(const LaunchContext& ctx, const std::array<double, 3>& u,
             std::optional<int> type) {
    if (!ctx.forces_requested)
        return;
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    AccReal* __restrict fx = f.span(kAtom_fx);
    AccReal* __restrict fy = f.span(kAtom_fy);
    AccReal* __restrict fz = f.span(kAtom_fz);
    const auto [a, b, c] = u;
    [[maybe_unused]] const int team = device::team_for(n, 4096);
    const auto apply = [&](auto selected) {
#pragma omp parallel for simd schedule(static)                                 \
    num_threads(team) if (parallel : team > 1)
        for (int i = 0; i < n; ++i) {
            if (!selected(i))
                continue;
            const double x = fx[i], y = fy[i], z = fz[i];
            const double s = x * a + y * b + z * c;
            if constexpr (Plane) {
                fx[i] = x - s * a;
                fy[i] = y - s * b;
                fz[i] = z - s * c;
            } else {
                fx[i] = s * a;
                fy[i] = s * b;
                fz[i] = s * c;
            }
        }
    };
    if (type) {
        const int* types = f.span(kAtom_type);
        apply([types, id = *type](int i) { return types[i] == id; });
    } else
        apply([](int) { return true; });
}
} // namespace

FixLineForce::FixLineForce(double dx, double dy, double dz,
                           std::optional<int> type_id)
    : direction_(unit_direction(dx, dy, dz, type_id)), type_id_(type_id) {}

void FixLineForce::build(const BuildContext& ctx) {
    if (type_id_)
        validate_types(ctx);
}

void FixLineForce::launch(const LaunchContext& ctx) {
    project<false>(ctx, direction_, type_id_);
}

FixPlaneForce::FixPlaneForce(double dx, double dy, double dz,
                             std::optional<int> type_id)
    : direction_(unit_direction(dx, dy, dz, type_id)), type_id_(type_id) {}

void FixPlaneForce::build(const BuildContext& ctx) {
    if (type_id_)
        validate_types(ctx);
}

void FixPlaneForce::launch(const LaunchContext& ctx) {
    project<true>(ctx, direction_, type_id_);
}
} // namespace ATV::cpu::md
