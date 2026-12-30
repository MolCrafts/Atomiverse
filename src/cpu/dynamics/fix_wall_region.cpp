#include "atomiverse/cpu/dynamics/fix_wall_region.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::md
{
FixWallRegion::FixWallRegion(std::array<double, 3> center, double radius, const std::string& side, double epsilon,
                             double cutoff, std::optional<int> axis, std::optional<int> group_mask)
    : center_(center), radius_(radius), sign_(side == "in" ? -1 : 1), epsilon_(epsilon), cutoff_(cutoff), axis_(axis),
      group_mask_(group_mask)
{
    if (side != "in" && side != "out")
        throw std::invalid_argument("FixWallRegion: use side 'in' or 'out'");
    if (axis && (*axis < 0 || *axis > 2))
        throw std::invalid_argument("FixWallRegion: omit axis or choose 0, 1 or 2");
    if (group_mask && *group_mask <= 0)
        throw std::invalid_argument("FixWallRegion: use a positive group_mask");
    for (double x : center)
    {
        if (!std::isfinite(x))
            throw std::invalid_argument("FixWallRegion: supply a finite center");
    }
    for (double x : {radius, epsilon, cutoff})
    {
        if (!std::isfinite(x) || x <= 0)
            throw std::invalid_argument("FixWallRegion: supply positive finite radius, epsilon and cutoff");
    }
}

namespace
{
double norm_squared(const std::array<double, 3>& q) { return q[0] * q[0] + q[1] * q[1] + q[2] * q[2]; }
} // namespace

double FixWallRegion::distance(std::array<double, 3> point) const
{
    for (int k = 0; k < 3; ++k)
    {
        if (!std::isfinite(point[k]))
            throw std::invalid_argument("FixWallRegion: supply a finite point");
        point[k] = axis_ == k ? 0.0 : point[k] - center_[k];
    }
    return sign_ * (std::sqrt(norm_squared(point)) - radius_);
}

void FixWallRegion::launch(const LaunchContext& ctx)
{
    if (ctx.runtime.mpi_size > 1)
        throw std::runtime_error("FixWallRegion: use a single rank");
    auto& f = ctx.frame;
    if (group_mask_ && !f.has("atoms", "group_mask"))
        throw std::invalid_argument("FixWallRegion: supply nonnegative atoms.group_mask");
    const int n = owned_count(ctx);
    if (!n)
    {
        energy_ = 0;
        reaction_ = {};
        return;
    }
    if (axis_ == 0)
    {
        apply<0>(ctx);
    }
    else if (axis_ == 1)
    {
        apply<1>(ctx);
    }
    else if (axis_ == 2)
    {
        apply<2>(ctx);
    }
    else
    {
        apply<3>(ctx);
    }
}

// Each projection streams just its radial columns. Axis 3 keeps all three.
template <int Axis>
void FixWallRegion::apply(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const auto* masks = group_mask_ ? f.span(kAtomGroupMask).data() : nullptr;
    const auto* x = f.span(kAtom_x).data();
    const auto* y = f.span(kAtom_y).data();
    const auto* z = f.span(kAtom_z).data();
    const double surface = radius_ * radius_;
    const double edge = std::max(0., radius_ + sign_ * cutoff_);
    const double margin = 8 * std::numeric_limits<double>::epsilon();
    const double limit = edge * edge * (1 + sign_ * margin);

    const auto radial = [&](int i) -> std::array<double, 3> {
        return {Axis == 0 ? 0. : x[i] - center_[0], Axis == 1 ? 0. : y[i] - center_[1],
                Axis == 2 ? 0. : z[i] - center_[2]};
    };
    // Validate every selected row before writing. Resolve near-equality in length units.
    int bad = n;
#pragma omp parallel for schedule(static) if (n >= 1024) reduction(min : bad)
    for (int i = 0; i < n; ++i)
    {
        if (masks && masks[i] < 0)
        {
            bad = std::min(bad, i);
            continue;
        }
        if (group_mask_ && !(masks[i] & *group_mask_))
            continue;
        const double r2 = norm_squared(radial(i));
        if (!std::isfinite(r2) ||
            (sign_ * (r2 - surface) <= margin * surface && sign_ * (std::sqrt(r2) - radius_) <= 0))
            bad = std::min(bad, i);
    }
    if (bad < n)
    {
        if (masks && masks[bad] < 0)
            throw std::invalid_argument("FixWallRegion: supply nonnegative atoms.group_mask");
        throw std::runtime_error("FixWallRegion: keep atom " + std::to_string(bad) + " strictly on side " + side());
    }
    auto* fx = ctx.forces_requested ? f.span(kAtom_fx).data() : nullptr;
    auto* fy = ctx.forces_requested ? f.span(kAtom_fy).data() : nullptr;
    auto* fz = ctx.forces_requested ? f.span(kAtom_fz).data() : nullptr;
    double energy = 0;
    double rx = 0;
    double ry = 0;
    double rz = 0;
    double xx = 0;
    double yy = 0;
    double zz = 0;
    double xy = 0;
    double xz = 0;
    double yz = 0;
#pragma omp parallel for schedule(static) if (n >= 1024) reduction(+ : energy, rx, ry, rz, xx, yy, zz, xy, xz, yz)
    for (int i = 0; i < n; ++i)
    {
        if (group_mask_ && !(masks[i] & *group_mask_))
            continue;
        const auto q = radial(i);
        const double r2 = norm_squared(q);
        if (r2 == 0 || sign_ * (r2 - limit) > 0)
            continue;
        const double rho = std::sqrt(r2);
        const double d = sign_ * (rho - radius_);
        if (d >= cutoff_)
            continue;
        // grad d = sign q/rho. The wall-to-atom displacement is d grad d.
        const double h = cutoff_ - d;
        const double normal = sign_ / rho;
        const double scale = 2 * epsilon_ * h * normal;
        const double a = scale * q[0];
        const double b = scale * q[1];
        const double c = scale * q[2];
        if (fx)
        {
            fx[i] += a;
            fy[i] += b;
            fz[i] += c;
        }
        energy += epsilon_ * h * h;
        rx -= a;
        ry -= b;
        rz -= c;
        if (ctx.stress_requested)
        {
            const double t = d * normal;
            xx += a * q[0] * t;
            yy += b * q[1] * t;
            zz += c * q[2] * t;
            xy += a * q[1] * t;
            xz += a * q[2] * t;
            yz += b * q[2] * t;
        }
    }
    f.meta.get(kEnergy) += energy;
    if (ctx.stress_requested)
    {
        auto& w = f.meta.get(kStress);
        w[0] += xx;
        w[1] += yy;
        w[2] += zz;
        w[3] += xy;
        w[4] += xz;
        w[5] += yz;
    }
    energy_ = energy;
    reaction_ = {rx, ry, rz};
}
} // namespace ATV::cpu::md
