#include "atomiverse/cpu/dynamics/fix_aveforce.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"

namespace ATV::cpu::md
{
FixAveForce::FixAveForce(std::optional<double> fx, std::optional<double> fy, std::optional<double> fz,
                         std::optional<int> type_id)
    : offsets_{fx, fy, fz}, type_id_(type_id)
{
    for (auto offset : offsets_)
    {
        if (offset && !std::isfinite(*offset))
            throw std::invalid_argument("FixAveForce: supply finite offsets");
    }
    if (type_id && *type_id <= 0)
        throw std::invalid_argument("FixAveForce: supply a positive type_id");
}

void FixAveForce::build(const BuildContext& ctx)
{
    if (ctx.runtime.mpi_size > 1)
        throw std::invalid_argument("FixAveForce requires single-rank Verlet");
    if (!type_id_)
        return;
    if (!ctx.frame.has("atoms", "type"))
        throw std::invalid_argument("FixAveForce: supply atoms.type_id (kAtom_type)");
    auto types = ctx.frame.span(kAtom_type);
    for (int i = 0, n = owned_count(ctx); i < n; ++i)
    {
        if (types[i] <= 0)
            throw std::invalid_argument("FixAveForce: supply positive atoms.type_id values");
    }
}

void FixAveForce::launch(const LaunchContext& ctx)
{
    if (!ctx.forces_requested)
        return;
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);
    [[maybe_unused]] const int team = device::team_for(n, 4096);
    const auto average = [&](auto selected) {
        double x = 0;
        double y = 0;
        double z = 0;
        int count = 0;
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1) reduction(+ : x, y, z, count)
        for (int i = 0; i < n; ++i)
        {
            if (!selected(i))
                continue;
            x += fx[i];
            y += fy[i];
            z += fz[i];
            ++count;
        }
        original_ = {x, y, z};
        if (count == 0)
            return;
        // Named copies: OpenMP cannot capture a structured binding.
        const auto dx = offsets_[0];
        const auto dy = offsets_[1];
        const auto dz = offsets_[2];
        if (!dx && !dy && !dz)
            return;
        const double tx = x / count + dx.value_or(0);
        const double ty = y / count + dy.value_or(0);
        const double tz = z / count + dz.value_or(0);
#pragma omp parallel for simd schedule(static) num_threads(team) if (parallel : team > 1)
        for (int i = 0; i < n; ++i)
        {
            if (!selected(i))
                continue;
            if (dx)
                fx[i] = tx;
            if (dy)
                fy[i] = ty;
            if (dz)
                fz[i] = tz;
        }
    };
    if (type_id_)
    {
        const int* types = f.span(kAtom_type);
        average([types, id = *type_id_](int i) { return types[i] == id; });
    }
    else
    {
        average([](int) { return true; });
    }
}
} // namespace ATV::cpu::md
