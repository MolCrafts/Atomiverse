#include "atomiverse/cpu/dynamics/fix_spring_couple.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::md
{
FixSpringCouple::FixSpringCouple(double K, int group_a, int group_b, std::array<std::optional<double>, 3> offset,
                                 double r0)
    : k_(K), r0_(r0), a_(group_a), b_(group_b), offset_(offset)
{
    if (a_ <= 0 || b_ <= 0 || a_ == b_ || !std::has_single_bit(static_cast<unsigned>(a_)) ||
        !std::has_single_bit(static_cast<unsigned>(b_)))
        throw std::invalid_argument("FixSpringCouple: choose two distinct positive group bits");
    if (!std::isfinite(K) || K <= 0 || !std::isfinite(r0) || r0 < 0)
        throw std::invalid_argument("FixSpringCouple: supply finite K > 0 and r0 >= 0");
    if (!offset[0] && !offset[1] && !offset[2])
        throw std::invalid_argument("FixSpringCouple: enable at least one offset axis");
    for (const auto v : offset)
    {
        if (v && !std::isfinite(*v))
            throw std::invalid_argument("FixSpringCouple: supply finite offsets or None");
    }
}
namespace
{
struct Moments
{
    double ma, mb;
    std::array<double, 3> a, b;
    const int* mask;
};

// A shared atom contributes to both first moments but needs only one lattice shift.
Moments group_moments(const Frame& f, int n, int a, int b, [[maybe_unused]] int team)
{
    const auto& atoms = f.block("atoms");
    if (!f.has("atoms", "mass") || atoms.unset("mass"))
        throw std::invalid_argument("FixSpringCouple: supply atoms.mass in run units");
    const auto& columns = atoms.columns();
    const auto column = columns.find(kAtomGroupMask.key);
    if (column == columns.end() || column->second.unset() || column->second.dtype() != kAtomGroupMask.dtype ||
        column->second.cols() != 1 || !(column->second.flags() & kColMigrate))
    {
        throw std::invalid_argument(
            "FixSpringCouple: supply atoms.group_mask as one integer per atom with kColMigrate");
    }
    const int* mask = f.span(kAtomGroupMask);
    const StorageReal* m = f.span(kAtom_mass);
    const ImageInt* image = f.span(kAtom_image);
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    double ma = 0;
    double mb = 0;
    double ax = 0;
    double ay = 0;
    double az = 0;
    double bx = 0;
    double by = 0;
    double bz = 0;
    bool invalid = false;
#pragma omp parallel for schedule(static) reduction(+ : ma, mb, ax, ay, az, bx, by, bz) reduction(|| : invalid)        \
    num_threads(team) if (team > 1)
    for (int i = 0; i < n; ++i)
    {
        invalid |= mask[i] < 0;
        if (!(mask[i] & (a | b)))
            continue;
        invalid |= !(m[i] > 0);
        const auto h = cpu::internal::image_offset(f.box, image, i);
        const double u = m[i] * (x[i] + h[0]);
        const double v = m[i] * (y[i] + h[1]);
        const double w = m[i] * (z[i] + h[2]);
        if (mask[i] & a)
        {
            ma += m[i];
            ax += u;
            ay += v;
            az += w;
        }
        if (mask[i] & b)
        {
            mb += m[i];
            bx += u;
            by += v;
            bz += w;
        }
    }
    if (invalid || !std::isfinite(ma) || !std::isfinite(mb) || ma <= 0 || mb <= 0)
    {
        throw std::invalid_argument("FixSpringCouple: use nonnegative masks and nonempty groups with "
                                    "finite positive masses");
    }
    return {ma, mb, {ax / ma, ay / ma, az / ma}, {bx / mb, by / mb, bz / mb}, mask};
}
} // namespace

void FixSpringCouple::build(const BuildContext& ctx)
{
    if (multi_rank_dd(ctx.runtime) || ctx.runtime.md.respa)
        throw std::runtime_error("FixSpringCouple: use single-rank Verlet");
    group_moments(ctx.frame, owned_count(ctx), a_, b_, 1);
}

void FixSpringCouple::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const int team = device::team_for(n, 4096);
    const auto group = group_moments(f, n, a_, b_, team);
    com_a_ = group.a;
    com_b_ = group.b;
    std::array<double, 3> d{};
    double rr = 0;
    for (int j = 0; j < 3; ++j)
    {
        if (const auto coordinate = offset_[j])
            d[j] = com_b_[j] - com_a_[j] - *coordinate;
        rr += d[j] * d[j];
    }
    // Clamp the radius in U and in the denominator only. The projected
    // displacement still vanishes at coincidence, even under compression.
    const double distance = std::sqrt(rr);
    const double r = std::max(distance, 1e-10);
    const double extension = r - r0_;
    const double scale = k_ * extension / r;
    energy_ = 0.5 * k_ * extension * extension;
    f.meta.get(kEnergy) += energy_;
    signed_force_ = scale * distance;
    for (int j = 0; j < 3; ++j)
        force_[j] = scale * d[j];
    if (!ctx.forces_requested)
        return;

    // dC_g/dx_i = m_i/M_g. Apply both loads in the same owned-row pass.
    // For an overlap, combine 1/Ma - 1/Mb before touching the physical
    // force. Equal masses then cancel exactly, even on a loaded atom.
    const double shared = (group.mb - group.ma) / std::max(group.ma, group.mb) / std::min(group.ma, group.mb);
    std::array<double, 3> fa{};
    std::array<double, 3> fb{};
    std::array<double, 3> both{};
    for (int j = 0; j < 3; ++j)
    {
        fa[j] = force_[j] / group.ma;
        fb[j] = -force_[j] / group.mb;
        both[j] = shared * force_[j];
    }
    const int* mask = group.mask;
    const StorageReal* m = f.span(kAtom_mass);
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
    for (int i = 0; i < n; ++i)
    {
        const int membership = mask[i] & (a_ | b_);
        if (!membership)
            continue;
        const auto& load = membership == a_ ? fa : (membership == b_ ? fb : both);
        fx[i] += m[i] * load[0];
        fy[i] += m[i] * load[1];
        fz[i] += m[i] * load[2];
    }
}
} // namespace ATV::cpu::md
