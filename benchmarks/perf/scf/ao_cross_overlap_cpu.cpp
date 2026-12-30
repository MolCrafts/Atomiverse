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
    if (residues < 1 || residues > (std::numeric_limits<int>::max() - 24) / 71)
        throw UsageError("Polyglycine needs a positive residue count fitting the target AO dimension");
    cpu::Frame source(7 * residues + 3);
    source.box = cpu::Box::cubic(3.61 * residues + 32.);
    int i = 0;
    const auto atom = [&](int number, double mass, double x, double y, double z) {
        source.span(kAtom_atomic_number)[i] = number;
        source.span(kAtom_mass)[i] = mass;
        source.span(kAtom_x)[i] = x;
        source.span(kAtom_y)[i] = y;
        source.span(kAtom_z)[i] = z;
        ++i;
    };
    // Alternate peptide planes and cap the NH2 and COOH termini.
    double direction = 1.;
    for (int r = 0; r < residues; ++r)
    {
        const double x = 3.61 * r;
        const double y = 0.70 * (r % 2);
        atom(7, 14.007, x, y, 0.);
        atom(1, 1.008, x - 0.04, y - 1.01 * direction, 0.);
        atom(6, 12.011, x + 1.20, y + 0.81 * direction, 0.);
        atom(1, 1.008, x + 1.18, y + 1.44 * direction, 0.89);
        atom(1, 1.008, x + 1.18, y + 1.44 * direction, -0.89);
        atom(6, 12.011, x + 2.48, y, 0.);
        atom(8, 15.999, x + 2.50, y - 1.23 * direction, 0.);
        direction = -direction;
    }
    atom(1, 1.008, -0.86, 0.51, 0.);
    atom(8, 15.999, 3.61 * residues, 0.70 * (residues % 2), 0.);
    atom(1, 1.008, 3.61 * residues + 0.82, 0.70 * (residues % 2) + 0.50 * direction, 0.);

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
