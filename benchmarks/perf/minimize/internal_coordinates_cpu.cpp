#include "../harness/perf.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/minimize/internal_coordinates.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_fourier.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "internal_coordinates.h"

namespace {
using namespace ATV;
using namespace atv_perf;

struct ForceCount : cpu::Component {
    BigInt calls = 0;
    std::string name() const override { return "force_count"; }
    bool trial_invariant() const override { return true; }
    void launch(const cpu::LaunchContext&) override { ++calls; }
    void initialize_forces(const cpu::LaunchContext&) override { ++calls; }
};

ATV_PERF_CASE(s, {"minimize.internal_coordinates.cpu",
                  Backend::cpu,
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
        ForceCount count;
        cpu::minimizer::InternalCoordinates optimizer;
        cpu::minimizer::Minimize driver;
        Sample(const cpu::Frame& f, int threads) : frame(f) {
            if (threads > 0)
                driver.set_threads(threads);
            driver.set_optimizer_ref(optimizer);
            driver.set_evaluator_ref(count);
            driver.add_criterion(cpu::ForceConverged{0, 0, 0, 0, 0});
            interactions(driver);
        }
    };
    s.warmup([&] {
        Sample run(start, s.threads());
        run.driver.run(run.frame, steps);
    });
    std::vector<std::unique_ptr<Sample>> runs;
    for (int i = 0; i < s.repeats(); ++i)
        runs.push_back(std::make_unique<Sample>(start, s.threads()));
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
    s.metric("force_evaluations", last.count.calls, "count");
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
