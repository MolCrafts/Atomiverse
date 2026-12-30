/// @brief Class2 angle: bend through sixth order, bond-bond and bond-angle terms.
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#include "bonded_walk.h"

namespace ATV::cpu
{
AngleClass2::AngleClass2(std::vector<AngleClass2Coeff> rows)
    : rows_(potentials::class2::prepare_rows(std::move(rows), "AngleClass2"))
{
}
void AngleClass2::build(const BuildContext& ctx)
{
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    internal::reserve_bonded_forces(ctx);
}
void AngleClass2::compute(const LaunchContext& ctx)
{
    const auto partner = ctx.frame.span(kAtom_angle_atom);
    internal::resolve_class2(ctx, cache_, rows_, ctx.frame.span(kAtom_num_angle), ctx.frame.span(kAtom_angle_type),
                             [&](const md::ResolveView& v, int center, int slot) {
                                 return std::array{v.resolve(partner(center, 2 * slot)), center,
                                                   v.resolve(partner(center, 2 * slot + 1))};
                             });
    internal::evaluate_class2(ctx, cache_, kEnergyAngle, name(), rows_);
}
} // namespace ATV::cpu
