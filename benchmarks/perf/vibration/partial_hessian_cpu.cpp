// atv_perf run --case vibration.partial-hessian-cpu --size 4096 --threads 1 --warmup 1 --repeats 5 --json -
// 4096 carbons, 4095 zero-rest bonds, rows 2016 through 2079 mobile (192 coordinates).
// AMD EPYC 9655, one thread, best of five calls after one warm-up. Native took 19.773 ms
// (1 min load 159.55). Python 3.12.3 driver.run_partial(frame) took 25.497 ms including
// Frame import (1 min load 159.55).
// Fixed-end Dirichlet chain, k=4 eV/Å², m=12.011 u. The sine spectrum has no executable to time.
#include "../core/perf.h"
#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/vibration/hessian.h"

#include <cmath>
#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"vibration.partial-hessian-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Anchored central differences and modes",
                  {"chain"}})
{
    log_init({.level = spdlog::level::warn});
    const int n = s.size(4096);
    constexpr int mobile = 64;
    if (n < mobile + 2)
        throw std::invalid_argument("Provide two or more fixed end sites around the 64 mobile carbons");
    const int first = (n - mobile) / 2;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(n + 5.);
    frame.block("atoms").insert("fixed", {.dtype = ColDType::Int});
    const auto fixed = frame.span(minimizer::kAtomFixed);
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_tag)[i] = 7 + 11 * i;
        frame.span(kAtom_atomic_number)[i] = 6;
        frame.span(kAtom_x)[i] = i + 1;
        frame.span(kAtom_y)[i] = 1;
        frame.span(kAtom_z)[i] = 1;
        fixed[i] = static_cast<int>(i < first || i >= first + mobile);
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, n);
    for (int i = 1; i < n; ++i)
        frame.add_bond(frame.span(kAtom_tag)[i - 1], frame.span(kAtom_tag)[i], 0);
    frame.build_special_list();

    cpu::vib::Hessian driver(298.15, 1.01325, 1, 1, "", "");
    driver.set_evaluator(cpu::BondHarmonic{{2.}, {0.}});
    driver.set_threads(s.threads());
    driver.build();
    cpu::vib::PartialHessianResult result{};
    auto run = [&] { result = driver.run_partial(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.check_invariant("mode_count_error", static_cast<double>(result.frequencies.size()) - 3 * mobile, 0, "count",
                      "All mobile coordinates");
    s.check_invariant("imaginary_modes", result.n_imaginary, 0, "count", "Positive Dirichlet spectrum");
    constexpr double pi = std::numbers::pi;
    const double fundamental = std::sqrt(16.0 / 12.011 * 1.6021766208e-19 * 1e20 * 6.022140857e26) *
                               std::sin(pi / (2 * (mobile + 1))) / (2 * pi * 29979245800.);
    s.check_invariant("frequency_error", result.frequencies(0) - fundamental, 1e-8 * fundamental, "cm^-1",
                      "Lowest fixed-end mode");
}
} // namespace
