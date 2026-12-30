#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "apply_wall.h"
#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/oscillating_efield.h"
#include "atomiverse/cpu/component/context.h"

namespace ATV::cpu::md
{
template <int P>
void FixWallLJ<P>::launch(const LaunchContext& ctx)
{
    if (!ramp_)
    {
        reaction_ = internal::apply_wall(ctx, wall_);
        return;
    }

    auto face = wall_;
    const auto& [stop, first, last] = *ramp_;
    BigInt step = ctx.step;
    if (step < last && ATV::md::internal::field_after_drift(ctx.stage, ctx.runtime.exec.initializing_forces))
        ++step;
    face.plane = step >= last ? stop : ATV::md::ramp_target(wall_.plane, stop, step, first, last);
    reaction_ = internal::apply_wall(ctx, face);
}

template class FixWallLJ<9>;
template class FixWallLJ<12>;
} // namespace ATV::cpu::md
