#include "../polyglycine_geometry.h"
#include "atomiverse/core/frame_schema.h"
#include "polyglycine.h"
#include <array>
#include <cmath>
#include <limits>
#include <xtensor-blas/xlinalg.hpp>

namespace atv_perf::polyglycine
{
using namespace ATV;
using namespace ATV::cpu::scf;

std::pair<cpu::Frame, cpu::Frame> chain(int residues)
{
    if (residues > (std::numeric_limits<int>::max() - 24) / 71)
        throw UsageError("Polyglycine needs a positive residue count fitting the target AO dimension");
    auto source = geometry(residues, false);
    cpu::Frame target = source;
    const std::array axes{kAtom_x, kAtom_y, kAtom_z};
    for (int j = 0; j < target.nlocal(); ++j)
    {
        for (int d = 0; d < 3; ++d)
            target.span(axes[d])[j] += 0.025 * std::sin((3 * j + d) * 0.71);
    }
    return {std::move(source), std::move(target)};
}

void check(Session& s, const OrbitalProjection& transfer, const cpu::Frame& source, const cpu::Frame& target,
           const RealMatrix& occupied, const OrbitalProjection::Result& result)
{
    using xt::linalg::dot;
    const auto& y = result.coefficients;
    const auto rhs = dot(transfer.cross_overlap(source, target), occupied);
    const OrbitalProjection square(transfer.target_basis(), transfer.target_basis());
    const auto lhs = dot(square.cross_overlap(target, target), y);
    s.metric("atoms", source.nlocal(), "count");
    s.metric("coefficient_norm", xt::linalg::norm(y), "1");
    s.check_invariant("normal_equations", xt::amax(xt::abs(lhs - rhs))(), 1e-9, "1", "S Y = T C");
    s.check_invariant("column_loss", result.projected_rank - static_cast<int>(occupied.shape(1)), 0., "count",
                      "Occupied RHF space retains its rank");
    s.check_invariant("target_loss", result.target_rank - static_cast<int>(y.shape(0)), 0., "count",
                      "Distorted def2-SVP basis retains its rank");
}
} // namespace atv_perf::polyglycine
