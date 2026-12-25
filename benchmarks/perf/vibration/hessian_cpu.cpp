// Public FD loop and projected modes for a regular tetrahedral spring network.
#include "../harness/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/vibration/hessian.h"

#include <cmath>

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"vibration.hessian.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Central differences and normal modes",
                  {"tetrahedron"}}) {
    log_init({.level = spdlog::level::warn});
    cpu::Frame frame(4);
    frame.box = cpu::Box::cubic(50);
    for (int i = 0; i < 4; ++i) {
        frame.span(kAtom_x)[i] = i < 2 ? 1 : -1;
        frame.span(kAtom_y)[i] = i % 2 ? -1 : 1;
        frame.span(kAtom_z)[i] = (i == 0 || i == 3) ? 1 : -1;
        frame.span(kAtom_atomic_number)[i] = 6;
        frame.span(kAtom_mass)[i] = 12.011;
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 4);
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j)
            frame.add_bond(i, j, 0);
    frame.build_special_list();

    cpu::vib::Hessian driver(298.15, 1.01325, 1, 1, "", "");
    driver.on(vib::Phase::force).add(cpu::BondHarmonic{{2}, {std::sqrt(8.)}});
    driver.set_threads(s.threads());
    driver.build();
    s.instrument(driver);
    auto run = [&] { driver.run(frame); };
    s.warmup(run);
    s.measure(1, "hessian", run);
    s.attach(driver);
    const auto& result = driver.last_result();
    s.check_invariant("mode_count_error",
                      static_cast<double>(result.frequencies.size()) - 6, 0,
                      "count", "12 coordinates less six rigid motions");
    s.check_invariant("curvature_error", result.hessian(0, 0) - 4, 1e-5,
                      "eV/Angstrom^2",
                      "Three springs, sum of squared x projections is one");
}
} // namespace
