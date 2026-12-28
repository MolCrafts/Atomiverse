/// @brief A central QM cube in a liquid-density nonperiodic solvent.
#include <algorithm>

#include "../harness/perf.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/multiscale/internal/qm_mm_vdw.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"multiscale.qmmm-mechanical",
                  Backend::cpu,
                  Scope::kernel,
                  "Mechanical QM-MM LJ and Coulomb cross energy and forces",
                  {"metal"}})
{
    const int side = s.size(37);
    if (side < 6 || side > 1290)
        throw UsageError("side must be in [6,1290]");
    const int n = side * side * side;
    cpu::Frame frame(n);
    std::vector<int> qm;
    const int start = (side - 4) / 2;
    for (int i = 0; i < n; ++i)
    {
        int x = i % side;
        int y = i / side % side;
        int z = i / side / side;
        frame.span(kAtom_x)[i] = 3.1 * x;
        frame.span(kAtom_y)[i] = 3.1 * y;
        frame.span(kAtom_z)[i] = 3.1 * z;
        frame.span(kAtom_type)[i] = 1 + i % 2;
        frame.span(kAtom_charge)[i] = i % 2 ? .25 : -.25;
        auto inside = [start](int v) { return v >= start && v < start + 4; };
        if (inside(x) && inside(y) && inside(z))
            qm.push_back(i);
    }
    cpu::multiscale::internal::QmMmVdw pairs({{1, 1, .006, 3.0}, {2, 2, .004, 2.8}}, 10);
    const double k = units::from_style("metal").coulomb_constant();
    std::pair<double, double> energy;
    auto run = [&] {
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::fill_n(frame.span(key).data(), n, 0.);
        energy = pairs.cross(frame, qm, true, k);
    };
    s.warmup(run);
    s.measure(1, "evaluation", run);
    s.metric("atoms", n, "count");
    s.metric("qm", qm.size(), "count");
    s.metric("energy", energy.first + energy.second, "eV");
}
} // namespace
