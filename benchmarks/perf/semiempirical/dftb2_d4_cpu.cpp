/// @file benchmarks/perf/semiempirical/dftb2_d4_cpu.cpp
/// @brief Antiparallel formamide stack, 3.46 Å spacing, --size molecules.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb2-d4-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular mio D4(BJ) formamide stack, SCC energy, charges and forces",
                  {"evaluate"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(160);
    cpu::Frame frame(6 * n);
    frame.box = cpu::Box(Mat3::diagonal(30., 30., n * 3.46 + 30.));
    for (int i = 0; i < n; ++i)
    {
        const double sign = i % 2 == 0 ? 1. : -1.;
        const auto place = [&](int index, int number, double x, double y, double z) {
            const int row = 6 * i + index;
            frame.span(kAtom_atomic_number)[row] = number;
            frame.span(kAtom_tag)[row] = row + 1;
            frame.span(kAtom_x)[row] = sign * x + .22 * (i % 2);
            frame.span(kAtom_y)[row] = sign * y + .07 * (i % 2);
            frame.span(kAtom_z)[row] = 3.46 * i + z;
        };
        place(0, 6, 0., 0., 0.);
        place(1, 8, 1.218, .04, -.02);
        place(2, 7, -.71, 1.15, .01);
        place(3, 1, -.54, -.954, .04);
        place(4, 1, -.23, 2.04, .03);
        place(5, 1, -1.72, 1.13, -.02);
    }
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster);
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    method.set_dispersion(DftbD4{});
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("dispersion", method.last_e_disp(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    const auto& q = method.last_charges();
    s.check_invariant("net_charge", std::abs(std::accumulate(q.begin(), q.end(), 0.)), 1e-8, "e", "Neutral stack");
    s.check_invariant("charge_residual", method.last_scc_residual(), method.tol(), "e", "Maximum SCC residual");
}
} // namespace
