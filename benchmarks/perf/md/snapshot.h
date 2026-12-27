/// @brief Per-rank owner snapshots for LAMMPS comparisons.
#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include <iomanip>
#include <ostream>

namespace atv_perf {
/// Owner rows only; compare.py joins the ranks by tag.
inline void write_snapshot(std::ostream& out, const ATV::cpu::Frame& state) {
    using namespace ATV;
    out << std::setprecision(17) << "# energy " << state.meta.get(kEnergy)
        << "\nid,x,y,z,fx,fy,fz\n";
    const auto tag = state.span(kAtom_tag);
    const auto x = state.span(kAtom_x), y = state.span(kAtom_y),
               z = state.span(kAtom_z);
    const auto fx = state.span(kAtom_fx), fy = state.span(kAtom_fy),
               fz = state.span(kAtom_fz);
    for (int i = 0; i < state.nlocal(); ++i)
        out << tag[i] << ',' << x[i] << ',' << y[i] << ',' << z[i] << ','
            << fx[i] << ',' << fy[i] << ',' << fz[i] << '\n';
}

} // namespace atv_perf
