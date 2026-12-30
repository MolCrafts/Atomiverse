/// @brief Class2 improper: out-of-plane and angle-angle terms.
#include "atomiverse/cpu/potentials/class2/improper_class2.h"
#include "bonded_walk.h"

namespace ATV::cpu
{
ImproperClass2::ImproperClass2(std::vector<ImproperClass2Coeff> rows)
    : rows_(potentials::class2::prepare_rows(std::move(rows), "ImproperClass2"))
{
}
void ImproperClass2::build(const BuildContext& ctx)
{
    cache_.flat.reserve(5ULL * ctx.frame.capacity() * ctx.frame.meta.get(kImproperPerAtom));
    internal::reserve_bonded_forces(ctx);
}
void ImproperClass2::compute(const LaunchContext& ctx)
{
    const auto partner = ctx.frame.span(kAtom_improper_atom);
    internal::resolve_class2(ctx, cache_, rows_, ctx.frame.span(kAtom_num_improper),
                             ctx.frame.span(kAtom_improper_type), [&](const md::ResolveView& v, int owner, int slot) {
                                 return std::array{v.resolve(partner(owner, 3 * slot)), owner,
                                                   v.resolve(partner(owner, 3 * slot + 1)),
                                                   v.resolve(partner(owner, 3 * slot + 2))};
                             });
    internal::evaluate_class2(ctx, cache_, kEnergyImproper, name(), rows_);
}
} // namespace ATV::cpu
