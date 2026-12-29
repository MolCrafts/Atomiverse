/// @file cpu/dynamics/fix_move.cpp
#include "atomiverse/cpu/dynamics/fix_move.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/dynamics/internal/move_origins.h"
#include "atomiverse/cpu/frame/frame.h"

#include <algorithm>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::md
{

FixMove::FixMove(Triple point, Triple axis, double period, int type_id, double dt)
    : type_id_(type_id), timestep_(checked_timestep(dt))
{
    if (type_id < 0)
        throw std::invalid_argument("FixMove: use a nonnegative atom type_id");
    for (int k = 0; k < 3; ++k)
    {
        if (!std::isfinite(point[k]) || !std::isfinite(axis[k]))
            throw std::invalid_argument("FixMove: point and axis must be finite");
    }
    const double scale = std::max({std::abs(axis[0]), std::abs(axis[1]), std::abs(axis[2])});
    if (scale == 0)
        throw std::invalid_argument("FixMove: rotation axis must be nonzero");
    if (!(period > 0) || !std::isfinite(period) || !std::isfinite(2 * std::numbers::pi / period))
        throw std::invalid_argument("FixMove: period and angular frequency must be finite and positive");
    // Scale first so even the largest and smallest finite directions normalize.
    for (double& a : axis)
        a /= scale;
    const double length = std::hypot(axis[0], axis[1], axis[2]);
    for (double& a : axis)
        a /= length;
    motion_ = Rotation{point, axis, period};
}

void FixMove::build(const BuildContext& ctx)
{
    if (multi_rank_dd(ctx.runtime))
    {
        throw std::runtime_error("FixMove: spatial decomposition is unsupported; "
                                 "trajectory origins are not migrated");
    }
    if (!timestep_)
        throw std::runtime_error("FixMove: register VelocityVerlet to supply the timestep");
    origins_.clear();
    origin_time_.reset();
    internal::for_each_move_origin(ctx.frame, owned_count(ctx), type_id_, [&](int, TagInt tag, const auto& origin) {
        if (!origins_.emplace(tag, origin).second)
            throw std::invalid_argument("FixMove: selected atoms must have unique global tags");
    });
    if (origins_.empty())
        throw std::runtime_error("FixMove: no atoms of requested type, set atoms.type_id to select driven atoms");
}

void FixMove::initialize_forces(const LaunchContext& ctx)
{
    // Continuation can refresh forces without rebuilding the origins.
    if (!origin_time_)
        origin_time_ = ctx.runtime.md.clock.time_at(ctx.step, timestep_.value());
    launch(ctx);
}

void FixMove::launch(const LaunchContext& ctx)
{
    if (!timestep_ || origins_.empty())
        throw std::runtime_error("FixMove: build the trajectory with a timestep before launch");
    if (multi_rank_dd(ctx.runtime))
    {
        throw std::runtime_error("FixMove: spatial decomposition is unsupported; "
                                 "trajectory origins are not migrated");
    }
    const int n = owned_count(ctx);
    const auto tags = std::as_const(ctx.frame).span(kAtom_tag);
    const auto type = ctx.frame.span(kAtom_type);
    // Resolve current rows by tag on every call: sorting cannot reassign an
    // existing origin to a different atom. New selected identities need build.
    for (int i = 0; i < n; ++i)
    {
        if (static_cast<int>(type[i]) == type_id_ && !origins_.contains(tags[i]))
        {
            throw std::runtime_error("FixMove: selected atom has no trajectory origin; rebuild "
                                     "after changing atom identities");
        }
    }
    // post_force: zero force so integrator does not fight the constraint.
    if (ctx.at(ATV::md::Phase::post_force))
    {
        if (ctx.forces_requested)
        {
            auto fx = ctx.frame.span(kAtom_fx);
            auto fy = ctx.frame.span(kAtom_fy);
            auto fz = ctx.frame.span(kAtom_fz);

            for (int i = 0; i < n; ++i)
            {
                if (static_cast<int>(type[i]) == type_id_)
                    fx[i] = fy[i] = fz[i] = 0;
            }
        }
        return;
    }
    if (!ctx.at(ATV::md::Phase::initial_integrate))
        return;

    auto x = ctx.frame.span(kAtom_x);
    auto y = ctx.frame.span(kAtom_y);
    auto z = ctx.frame.span(kAtom_z);
    auto vx_a = ctx.frame.span(kAtom_vx);
    auto vy_a = ctx.frame.span(kAtom_vy);
    auto vz_a = ctx.frame.span(kAtom_vz);
    const auto image = std::as_const(ctx.frame).span(kAtom_image);
    // The driver numbers the first drift zero.
    const double t = ctx.runtime.md.clock.time_at(ctx.step + 1, timestep_.value()) - origin_time_.value_or(0.0);
    const auto drift = [&](auto trajectory) {
        bool first = true;
        for (int i = 0; i < n; ++i)
        {
            if (static_cast<int>(type[i]) != type_id_)
                continue;
            const auto& origin = origins_.at(tags[i]);
            const auto [position, v] = trajectory(Vec3{origin[0], origin[1], origin[2]});
            // The normal PBC stage accounts for new crossings.
            const auto shift = internal::image_offset(ctx.frame.box, image, i);
            x[i] = static_cast<StorageReal>(position.x() - shift.x());
            y[i] = static_cast<StorageReal>(position.y() - shift.y());
            z[i] = static_cast<StorageReal>(position.z() - shift.z());
            vx_a[i] = static_cast<StorageReal>(v.x());
            vy_a[i] = static_cast<StorageReal>(v.y());
            vz_a[i] = static_cast<StorageReal>(v.z());
            if (first)
            {
                last_z_ = position.z();
                first = false;
            }
        }
    };
    if (const auto* linear = std::get_if<Triple>(&motion_))
    {
        const Vec3 v{(*linear)[0], (*linear)[1], (*linear)[2]};
        const auto shift = v * t;
        drift([&](const Vec3& origin) { return std::pair{origin + shift, v}; });
        return;
    }

    // Rodrigues' R = c I + (1-c) u u^T + s [u]x, shared by all selected atoms.
    // Differentiate R(t) d0 to obtain omega u cross d at the same phase.
    const auto& [point, axis, period] = rotation();
    const auto [a, b, c] = axis;
    const Vec3 center{point[0], point[1], point[2]};
    const double omega = 2 * std::numbers::pi / period;
    const Vec3 angular = Vec3{a, b, c} * omega;
    const double cosine = std::cos(omega * t);
    const double sine = std::sin(omega * t);
    const double h = 1 - cosine;
    const Vec3 row_x{cosine + h * a * a, h * a * b - sine * c, h * a * c + sine * b};
    const Vec3 row_y{h * a * b + sine * c, cosine + h * b * b, h * b * c - sine * a};
    const Vec3 row_z{h * a * c - sine * b, h * b * c + sine * a, cosine + h * c * c};
    drift([&](const Vec3& origin) {
        const auto r = origin - center;
        const Vec3 d{row_x.dot(r), row_y.dot(r), row_z.dot(r)};
        return std::pair{center + d, angular.cross(d)};
    });
}

void FixMove::destroy(const DestroyContext& /*ctx*/)
{
    origins_.clear();
    origin_time_.reset();
}

} // namespace ATV::cpu::md
