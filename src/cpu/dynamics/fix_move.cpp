/// @file cpu/dynamics/fix_move.cpp
#include "atomiverse/cpu/dynamics/fix_move.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/dynamics/internal/move_origins.h"
#include "atomiverse/cpu/frame/frame.h"

#include <stdexcept>
#include <utility>

namespace ATV::cpu::md
{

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
    origin_step_.reset();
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
    if (!origin_step_)
        origin_step_ = ctx.step;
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
    const double t = static_cast<double>(ctx.step - origin_step_.value_or(0) + 1) * *timestep_;
    const double dx = vx_ * t;
    const double dy = vy_ * t;
    const double dz = vz_ * t;
    bool first = true;
    for (int i = 0; i < n; ++i)
    {
        if (static_cast<int>(type[i]) != type_id_)
            continue;
        const auto& origin = origins_.at(tags[i]);
        // Leave wrapping to the normal PBC stage. Subtract exactly the
        // translations already counted, even after a neighbor rebuild.
        const auto shift = internal::image_offset(ctx.frame.box, image, i);
        x[i] = static_cast<StorageReal>(origin[0] + dx - shift[0]);
        y[i] = static_cast<StorageReal>(origin[1] + dy - shift[1]);
        z[i] = static_cast<StorageReal>(origin[2] + dz - shift[2]);
        vx_a[i] = static_cast<StorageReal>(vx_);
        vy_a[i] = static_cast<StorageReal>(vy_);
        vz_a[i] = static_cast<StorageReal>(vz_);
        if (first)
        {
            last_z_ = origin[2] + dz;
            first = false;
        }
    }
}

void FixMove::destroy(const DestroyContext& /*ctx*/)
{
    origins_.clear();
    origin_step_.reset();
}

} // namespace ATV::cpu::md
