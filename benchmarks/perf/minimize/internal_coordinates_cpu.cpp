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

void interactions(auto& driver) {
    driver.set_neighbor(cpu::md::NeighborList<>{2.5, 0.3, 1, 0, true});
    driver.set_evaluator(
        cpu::PairLJCut{0.01, 1, 2.5}.set_special_bonds(0, 0, 0));
    driver.set_evaluator(cpu::BondHarmonic{{5.}, {1.15}});
    driver.set_evaluator(cpu::AngleHarmonic{{1.}, {1.2}});
    driver.set_evaluator(cpu::DihedralFourier{{{{0.1, 3, 0}}}});
    driver.build();
}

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
    const double a = std::cbrt(4. / 0.8);
    if (side * a < 5.6)
        throw UsageError("Box must span two neighbor cutoffs");
    const int n = 4 * side * side * side;
    cpu::Frame start(n);
    start.box = cpu::Box::cubic(side * a);
    for (int i = 0; i < n; ++i) {
        int cell = i / 4, b = i % 4;
        start.span(kAtom_tag)[i] = i + 1;
        start.span(kAtom_mass)[i] = 12;
        start.span(kAtom_type)[i] = 0;
        int d = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            double offset = b == 0 || b == d + 1 ? 0.25 : 0.75;
            start.span(key)[i] =
                a * (cell % side + offset + 0.04 * std::sin(i * 1.7 + d));
            cell /= side;
            ++d;
        }
    }
    start.clear_tag_index();
    start.rebuild_tag_index(0, n);
    for (int i = 1; i <= n; i += 4) {
        for (int j = 0; j < 3; ++j)
            start.add_bond(i + j, i + j + 1, 0);
        for (int j = 0; j < 2; ++j)
            start.add_angle(i + j, i + j + 1, i + j + 2, 0);
        start.add_dihedral(i, i + 1, i + 2, i + 3, 0);
    }
    start.build_special_list();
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
