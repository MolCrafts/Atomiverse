// Dense molecular projection and the corresponding bulk force sample.
#include "../harness/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/vibration/hessian.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"vibration.hessian-lj.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Unshifted LJ at reduced density 0.8",
                  {"dense", "bulk-force"}}) {
    log_init({.level = spdlog::level::warn});
    const bool dense = s.variant() == "dense";
    const int side = s.size(dense ? 6 : 37);
    if (side < 6
        || side > std::cbrt(std::numeric_limits<int>::max() / (dense ? 3 : 1)))
        throw std::invalid_argument(
            "LJ lattice side must fit the cutoff and local atom count");
    const int n = side * side * side;
    constexpr double sigma = 3.4, cutoff = 2.5 * sigma;
    const double spacing = sigma / std::cbrt(0.8);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < n; ++i) {
        frame.span(kAtom_x)[i] =
            spacing * (i % side + 0.5 + 0.015 * std::sin(i));
        frame.span(kAtom_y)[i] =
            spacing * ((i / side) % side + 0.5 + 0.015 * std::cos(i));
        frame.span(kAtom_z)[i] = spacing * (i / (side * side) + 0.5);
        frame.span(kAtom_atomic_number)[i] = 6;
        frame.span(kAtom_mass)[i] = 12.011;
    }
    s.metric("atoms", n, "count");
    auto measure = [&](auto& driver) {
        cpu::md::NeighborList<> neighbors{cutoff, 0.3 * sigma};
        neighbors.set_atom_sort(0, 0, false);
        driver.set_neighbor(std::move(neighbors));
        driver.set_evaluator(
            cpu::PairLJCut{0.0104, sigma, cutoff}.set_energy_shift(false));
        driver.set_threads(s.threads());
        driver.build();
        s.instrument(driver);
        auto run = [&] { driver.run(frame); };
        s.warmup(run);
        s.measure(1, dense ? "hessian" : "force", run);
        s.attach(driver);
    };
    if (dense) {
        cpu::vib::Hessian driver(298.15, 1.01325, 1, 1, "", "");
        measure(driver);
        s.check_invariant(
            "mode_count_error",
            static_cast<double>(driver.last_result().frequencies.size())
                - (3 * n - 6),
            0, "count", "Six rigid motions removed");
    } else {
        frame.span(kAtom_x)[0] += 0.001;
        cpu::Evaluate driver;
        measure(driver);
        s.metric("energy", frame.meta.get(kEnergy), "eV");
    }
}
} // namespace
