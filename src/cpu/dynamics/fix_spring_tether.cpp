/// @file cpu/dynamics/fix_spring_tether.cpp
#include "atomiverse/cpu/dynamics/fix_spring_tether.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::md
{
FixSpringTether::FixSpringTether(double K, std::array<std::optional<double>, 3> anchor, double r0,
                                 std::optional<int> group_mask)
    : k_(K), anchor_(anchor), r0_(r0), mask_(group_mask)
{
    if (!std::isfinite(K) || K <= 0 || !std::isfinite(r0) || r0 < 0)
        throw std::invalid_argument("FixSpringTether: use finite K > 0 and r0 >= 0");
    if (mask_ && *mask_ <= 0)
        throw std::invalid_argument("FixSpringTether: use a positive group_mask");
    if (!anchor[0] && !anchor[1] && !anchor[2])
        throw std::invalid_argument("FixSpringTether: enable at least one anchor axis");
    for (const auto coordinate : anchor)
    {
        if (coordinate && !std::isfinite(*coordinate))
            throw std::invalid_argument("FixSpringTether: supply finite anchor coordinates");
    }
}

namespace
{
// The mask travels with the atoms. Re-read it and sum the masses together
// with the first moments so a new Frame or spatial sort cannot stale a cache.
struct Moments
{
    double total;
    std::array<double, 3> center;
    const int* groups;
};

Moments group_moments(const Frame& frame, int n, std::optional<int> mask, [[maybe_unused]] int team)
{
    const int* groups = nullptr;
    if (mask)
    {
        constexpr auto how_to = "FixSpringTether: supply atoms.group_mask as one integer per atom with kColMigrate";
        const auto& columns = frame.block(kAtomGroupMask.block).columns();
        const auto column = columns.find(kAtomGroupMask.key);
        if (column == columns.end() || column->second.dtype() != kAtomGroupMask.dtype)
            throw std::invalid_argument(how_to);
        const auto values = frame.span(kAtomGroupMask);
        if (values.cols() != 1 || !(column->second.flags() & kColMigrate))
            throw std::invalid_argument(how_to);
        groups = values.data();
    }
    const StorageReal* mass = frame.span(kAtom_mass);
    const ImageInt* image = frame.span(kAtom_image);
    const StorageReal* x = frame.span(kAtom_x);
    const StorageReal* y = frame.span(kAtom_y);
    const StorageReal* z = frame.span(kAtom_z);
    double total = 0;
    double sx = 0;
    double sy = 0;
    double sz = 0;
    bool invalid = false;
#pragma omp parallel for schedule(static) reduction(+ : total, sx, sy, sz) reduction(|| : invalid)                     \
    num_threads(team) if (team > 1)
    for (int i = 0; i < n; ++i)
    {
        if (mask)
        {
            invalid |= groups[i] < 0;
            if (!(groups[i] & *mask))
                continue;
        }
        const double m = mass[i];
        invalid |= !(m > 0);
        const auto shift = cpu::internal::image_offset(frame.box, image, i);
        total += m;
        sx += m * (x[i] + shift[0]);
        sy += m * (y[i] + shift[1]);
        sz += m * (z[i] + shift[2]);
    }
    if (invalid || !std::isfinite(total) || total <= 0)
    {
        throw std::invalid_argument("FixSpringTether: supply nonnegative atoms.group_mask values and select a "
                                    "nonempty group with finite positive masses and total mass");
    }
    return {total, {sx / total, sy / total, sz / total}, groups};
}
} // namespace

void FixSpringTether::build(const BuildContext& ctx)
{
    if (multi_rank_dd(ctx.runtime) || ctx.runtime.md.respa)
        throw std::runtime_error("FixSpringTether: use single-rank Verlet");
    group_moments(ctx.frame, owned_count(ctx), mask_, 1);
}

void FixSpringTether::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    const int n = owned_count(ctx);
    const int team = device::team_for(n, 4096);
    const auto group = group_moments(frame, n, mask_, team);
    com_ = group.center;
    std::array<double, 3> d{};
    double squared = 0;
    for (int j = 0; j < 3; ++j)
    {
        if (const auto coordinate = anchor_[j])
            d[j] = com_[j] - *coordinate;
        squared += d[j] * d[j];
    }
    // Regularize only the radius. Inside the guard the force magnitude
    // still scales with the actual displacement, reaching zero at the anchor.
    const double distance = std::sqrt(squared);
    const double r = std::max(distance, 1e-10);
    const double extension = r - r0_;
    energy_ = 0.5 * k_ * extension * extension;
    frame.meta.get(kEnergy) += energy_;
    const double scale = -k_ * extension / r;
    for (int j = 0; j < 3; ++j)
        force_[j] = scale * d[j];
    signed_force_ = std::copysign(std::abs(scale) * distance, extension);
    if (!ctx.forces_requested)
        return;

    // dC/dx_i = m_i/M. Each owned row has a single writer.
    const StorageReal* mass = frame.span(kAtom_mass);
    AccReal* fx = frame.span(kAtom_fx);
    AccReal* fy = frame.span(kAtom_fy);
    AccReal* fz = frame.span(kAtom_fz);
    const double ax = force_[0] / group.total;
    const double ay = force_[1] / group.total;
    const double az = force_[2] / group.total;
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
    for (int i = 0; i < n; ++i)
    {
        if (mask_ && !(group.groups[i] & *mask_))
            continue;
        fx[i] += mass[i] * ax;
        fy[i] += mass[i] * ay;
        fz[i] += mass[i] * az;
    }
}
} // namespace ATV::cpu::md
