#include <cmath>
#include <numeric>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn0-spin-cpu --size 960 --threads 1
// C960H1921, neutral doublet at 0 K. Alternate five calls after warm-up
// with libxtb 6.8.0 singlepoint (GFN0, accuracy 1, one unpaired electron).
// The hardware and best times are recorded in benchmarks/results.csv.
ATV_PERF_CASE(s, {"semiempirical.gfn0-spin-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN0 forces on a terminal alkyl doublet, size in carbons",
                  {"doublet"},
                  0.03,
                  1e-5})
{
    const int carbons = s.size(128);
    const BigInt calls = s.steps(1);
    cpu::Frame frame(3 * carbons + 1);
    // All-trans C_k H_(2k+1), C-C 1.54 Å and C-H 1.09 Å. The backbone
    // alternates along y. Only the first end has a third hydrogen.
    const double t = std::sqrt(2.0 / 3.0);
    const double d = std::sqrt(1.0 / 3.0);
    auto place = [&](int i, int z, double x, double y, double height) {
        frame.span(kAtom_atomic_number)[i] = z;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = height;
    };
    for (int i = 0; i < carbons; ++i)
    {
        const double x = i * 1.54 * t;
        const double y = (i % 2) * 1.54 * d;
        const double hy = y - (1 - 2 * (i % 2)) * 1.09 * d;
        place(3 * i, 6, x, y, 0);
        place(3 * i + 1, 1, x, hy, 1.09 * t);
        place(3 * i + 2, 1, x, hy, -1.09 * t);
    }
    place(3 * carbons, 1, -1.09 * t, 1.09 * d, 0);

    cpu::semiempirical::GFN0 method(0, 2);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(static_cast<double>(calls), "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            run();
    });
    auto sum = [&](auto key) {
        auto col = frame.span(key);
        return std::accumulate(col.data(), col.data() + frame.nlocal(), 0.0);
    };
    s.check_invariant("net_charge", sum(kAtom_charge), 1e-9, "e", "neutral radical");
    s.check_invariant("net_force", std::hypot(sum(kAtom_fx), sum(kAtom_fy), sum(kAtom_fz)), 1e-8, "eV/A",
                      "translation invariance");
}
} // namespace
