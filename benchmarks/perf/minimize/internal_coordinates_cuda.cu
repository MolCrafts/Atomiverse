#include "../harness/perf.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cuda/minimize/internal_coordinates.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
#include "internal_coordinates.h"

namespace {
namespace gpu = ATV::cuda;
using namespace ATV;
using namespace atv_perf;

void interactions(gpu::minimizer::Minimize& driver) {
    driver.set_neighbor(gpu::NeighborList{2.5, 0.3});
    driver.set_evaluator(
        gpu::PairLJCut{0.01, 1, 2.5}.set_special_bonds(0, 0, 0));
    driver.set_evaluator(gpu::BondHarmonic{{5.}, {1.15}});
    driver.set_evaluator(gpu::AngleHarmonic{{1.}, {1.2}});
    driver.set_evaluator(gpu::DihedralFourier{{{{0.1, 3, 0}}}});
    driver.build();
}

ATV_PERF_CASE(s, {"minimize.internal_coordinates.cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Wilson-coordinate iterations on periodic four-site chains",
                  {"chains"},
                  0.03,
                  1e-5}) {
    log_init(LogConfig{.level = spdlog::level::warn});
    const int side = s.size(23);
    const BigInt steps = s.steps(10);
    auto start = chains(side);
    const int n = start.nlocal();
    struct Sample {
        cpu::Frame frame;
        gpu::minimizer::InternalCoordinates optimizer;
        gpu::minimizer::Minimize driver;
        Sample(const cpu::Frame& f) : frame(f) {
            driver.set_optimizer_ref(optimizer);
            driver.add_criterion(gpu::ForceConverged{0, 0, 0, 0, 0});
            interactions(driver);
        }
    };
    s.warmup([&] {
        Sample run(start);
        run.driver.run(run.frame, steps);
    });
    std::vector<std::unique_ptr<Sample>> runs;
    for (int i = 0; i < s.repeats(); ++i)
        runs.push_back(std::make_unique<Sample>(start));
    int next = 0;
    s.measure(steps, "iteration", [&] {
        auto& run = *runs[next++];
        if (run.driver.run(run.frame, steps) != steps
            || run.driver.stop_reason() == "internal_line_search_failed")
            throw std::runtime_error(
                "Incomplete internal-coordinate minimization");
    });
    auto& last = *runs.back();
    s.metric("atoms", n, "count");
    s.metric("moves", steps, "count");
    s.metric("inner_iterations", last.optimizer.inner_iterations(), "count");
    cpu::Evaluate eval;
    interactions(eval);
    double final = last.frame.meta.get(kEnergy);
    eval.run(start);
    eval.run(last.frame);
    s.check_cpu_twin("energy", final, last.frame.meta.get(kEnergy),
                     1e-10 * std::max(1., std::abs(final)), 0., "eV",
                     "Fresh Evaluate with rebuilt neighbors");
    s.check_invariant("energy_increase",
                      std::max(0., final - start.meta.get(kEnergy)), 0., "eV",
                      "Global energy must decrease");
}
} // namespace
