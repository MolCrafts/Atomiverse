/// @file benchmarks/perf/semiempirical/dftb2_charge_derivatives_cpu.cpp
/// @brief All molecular charge derivatives of an antiparallel stack of formamide.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_perf;

// Time charge_derivatives after the ground-state calculation. Atomic SCC
// to 1e-11 e, mio-1-1 at 0 K, six atoms per formamide, 3.46 Å layer spacing.
// atv_perf run --case semiempirical.dftb2-charge-derivatives-cpu --size 8 --threads 1
// AMD EPYC 9965, one active thread each, 48 atoms. Best of five alternating
// calls after a warm-up pair. Python charge_derivatives took 0.143049 s,
// DFTB+ 26.1 dftbp_get_charge_dxatom took 2.777042 s. Maximum difference
// over all components was 6.85e-6 e/Å or less in every pair.
ATV_PERF_CASE(s, {"semiempirical.dftb2-charge-derivatives-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Mulliken response of a molecular formamide stack, --size molecules",
                  {"response"}})
{
    const int molecules = s.size(8);
    constexpr int species[]{6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3]{{0, 0, 0},         {1.22, .03, -.02},   {-.67, 1.17, .04},
                              {-.54, -.96, .05}, {-1.68, 1.16, -.05}, {-.18, 2.05, .1}};
    const int n = 6 * molecules;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(100.);
    for (int a = 0; a < n; ++a)
    {
        const int i = a / 6;
        const auto& r = xyz[a % 6];
        const double sign = i % 2 == 0 ? 1. : -1.;
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_atomic_number)[a] = species[a % 6];
        frame.span(kAtom_x)[a] = sign * r[0] + .22 * (i % 2);
        frame.span(kAtom_y)[a] = sign * r[1] + .07 * (i % 2);
        frame.span(kAtom_z)[a] = r[2] + 3.46 * i;
    }
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster);
    method.set_convergence(1e-11);
    method.set_max_iter(300);
    method.calc_energy(frame);
    std::vector<double> result;
    auto call = [&] { result = method.charge_derivatives(); };
    s.warmup(call);
    s.measure(1, "call", call);
    if (result.size() != 3 * static_cast<std::size_t>(n) * n)
        throw std::runtime_error("Incomplete charge response");
    double charge = 0.;
    double motion = 0.;
    for (int a = 0; a < n; ++a)
    {
        for (int k = 0; k < 3; ++k)
        {
            double total = 0.;
            double translation = 0.;
            for (int b = 0; b < n; ++b)
            {
                total += result[(3 * a + k) * n + b];
                translation += result[(3 * b + k) * n + a];
            }
            charge = std::max(charge, std::abs(total));
            motion = std::max(motion, std::abs(translation));
        }
    }
    s.check_invariant("charge", charge, 1e-6, "e/Å", "Fixed total charge");
    s.check_invariant("translation", motion, 1e-6, "e/Å", "Rigid translations leave each charge unchanged");
}
} // namespace
