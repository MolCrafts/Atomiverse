#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "core/perf.h"
#include <limits>

namespace atv_perf::polyglycine
{
/// H-(Gly)n-OH in Å. The radical lacks one H on the first alpha carbon.
inline ATV::cpu::Frame geometry(int residues, bool radical)
{
    using namespace ATV;
    if (residues < 1 || residues > (std::numeric_limits<int>::max() - 3) / 7)
        throw UsageError("Polyglycine needs a positive residue count fitting the atom count");
    cpu::Frame source(7 * residues + 3 - static_cast<int>(radical));
    source.box = cpu::Box::cubic(3.61 * residues + 32.);
    int i = 0;
    const auto atom = [&](int number, double mass, double x, double y, double z) {
        source.span(kAtom_atomic_number)[i] = number;
        source.span(kAtom_tag)[i] = i + 1;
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
        if (!radical || r != 0)
            atom(1, 1.008, x + 1.18, y + 1.44 * direction, -0.89);
        atom(6, 12.011, x + 2.48, y, 0.);
        atom(8, 15.999, x + 2.50, y - 1.23 * direction, 0.);
        direction = -direction;
    }
    atom(1, 1.008, -0.86, 0.51, 0.);
    atom(8, 15.999, 3.61 * residues, 0.70 * (residues % 2), 0.);
    atom(1, 1.008, 3.61 * residues + 0.82, 0.70 * (residues % 2) + 0.50 * direction, 0.);
    return source;
}
} // namespace atv_perf::polyglycine
