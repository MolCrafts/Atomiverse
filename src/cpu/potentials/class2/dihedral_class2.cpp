/// @brief Class2 dihedral: Fourier torsion plus its bond, angle and bond-bond
///        cross terms.
#include "atomiverse/cpu/potentials/class2/dihedral_class2.h"
#include "atomiverse/core/log.h"
#include "bonded_walk.h"

#include <utility>

namespace ATV::cpu
{
namespace
{
/// Name the four atoms whose projected cosine lies outside [-1, 1].
void warn_bad_geometry(const Frame& frame, const int* t, double projected)
{
    const auto tags = frame.span(kAtom_tag);
    ATV_WARN_CAT("md", "dihedral/class2: projected cosine {} for atom tags {} {} {} {}; check geometry", projected,
                 tags[t[0]], tags[t[1]], tags[t[2]], tags[t[3]]);
}
} // namespace

DihedralClass2::DihedralClass2(std::vector<DihedralClass2Coeff> rows)
    : rows_(potentials::class2::prepare_rows(std::move(rows), "DihedralClass2"))
{
}
void DihedralClass2::build(const BuildContext& ctx)
{
    cache_.flat.reserve(5ULL * ctx.frame.capacity() * ctx.frame.meta.get(kDihedralPerAtom));
    internal::reserve_bonded_forces(ctx);
}
void DihedralClass2::compute(const LaunchContext& ctx)
{
    const auto partner = ctx.frame.span(kAtom_dihedral_atom);
    internal::resolve_class2(ctx, cache_, rows_, ctx.frame.span(kAtom_num_dihedral),
                             ctx.frame.span(kAtom_dihedral_type), [&](const md::ResolveView& v, int owner, int slot) {
                                 return std::array{v.resolve(partner(owner, 3 * slot)), owner,
                                                   v.resolve(partner(owner, 3 * slot + 1)),
                                                   v.resolve(partner(owner, 3 * slot + 2))};
                             });
    // Outside 1 + TOLERANCE warn, then clamp.
    internal::evaluate_class2(ctx, cache_, kEnergyDihedral, name(), rows_, [&](const int* t, const auto& term) {
        if (std::abs(term.projected) > 1.05)
            warn_bad_geometry(ctx.frame, t, term.projected);
    });
}
} // namespace ATV::cpu
