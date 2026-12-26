// Connected carbon spring network. Each zero-rest bond has Hessian kI,
// so only translations are null before projection of the rigid motions.
#include "../harness/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/vibration/hessian.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/vibration/hessian.cuh"
#endif

#include <cmath>
#include <stdexcept>

namespace {
using namespace ATV;
using namespace atv_perf;

template <class Driver>
void measure(Session& s, Driver& driver) {
    log_init({.level = spdlog::level::warn});
    int n = s.size(512);
    if (n < 4)
        throw std::invalid_argument("RRHO needs at least four network sites");
    int side = static_cast<int>(std::ceil(std::cbrt(n)));
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(4 * side);
    for (int i = 0; i < n; ++i) {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = i % side;
        frame.span(kAtom_y)[i] = (i / side) % side;
        frame.span(kAtom_z)[i] = i / (side * side);
        frame.span(kAtom_atomic_number)[i] = 6;
        frame.span(kAtom_mass)[i] = 12.011;
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, n);
    int bonds = 0;
    for (int i = 0; i < n; ++i)
        for (int stride : {1, side, side * side})
            if ((i / stride) % side != 0) {
                frame.add_bond(i + 1, i + 1 - stride, 0);
                ++bonds;
            }
    frame.build_special_list();
    driver.build();
    s.instrument(driver);
    auto run = [&] { driver.run(frame); };
    s.warmup(run);
    s.measure(1, "hessian", run);
    s.attach(driver);
    const auto& result = driver.last_result();
    s.check_invariant("mode_count_error",
                      double(result.frequencies.size()) - (3 * n - 6), 0,
                      "count", "Nonlinear rotor");
    s.check_invariant("imaginary_modes", result.n_imaginary, 0, "count",
                      "Positive internal curvature");
    s.metric("bonds", bonds, "count");
    s.metric("zpe", result.zpe, "Eh");
    s.metric("u", result.u_tot, "Eh");
    s.metric("h", result.h_tot, "Eh");
    s.metric("g", result.g_tot, "Eh");
    s.metric("g_thermal", result.g_thermal, "Eh");
    s.metric("s_elec", result.s_elec, "Eh/K");
    s.metric("s_trans", result.s_trans, "Eh/K");
    s.metric("s_rot", result.s_rot, "Eh/K");
    s.metric("s_vib", result.s_vib, "Eh/K");
    s.metric("s_tot", result.s_tot, "Eh/K");
}

ATV_PERF_CASE(s, {"vibration.rrho.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Hessian, projected modes and RRHO",
                  {"network"}}) {
    cpu::vib::Hessian driver(298.15, 1.01325, 1, 1, "", "");
    driver.on(vib::Phase::force).add(cpu::BondHarmonic{{2}, {0}});
    driver.set_threads(s.threads());
    measure(s, driver);
}
#ifdef ATV_HAS_CUDA
ATV_PERF_CASE(s, {"vibration.rrho.cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Hessian, projected modes and RRHO",
                  {"network"}}) {
    ATV::cuda::vib::Hessian driver;
    driver.set_evaluator(ATV::cuda::BondHarmonic{{2}, {0}});
    measure(s, driver);
}
#endif
} // namespace
