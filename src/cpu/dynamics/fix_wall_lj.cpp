#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "apply_wall.h"
namespace ATV::cpu::md {
template <int P>
void FixWallLJ<P>::launch(const LaunchContext& ctx) {
    reaction_ = internal::apply_wall(ctx, wall_);
}

template class FixWallLJ<9>;
template class FixWallLJ<12>;
} // namespace ATV::cpu::md
