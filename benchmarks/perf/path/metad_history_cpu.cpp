/// @brief Export and restore a tagged distance bias on a metal-unit LJ liquid.
// atv_perf run --case path.metad-history-cpu --size 37 --steps 100 --threads 1 --warmup 1 --repeats 5
// 50,653 atoms, 0.0177/A^3, 0.3 A skin, 1 fs Verlet. Export at call 30,002 and finish with 10,033 hills.
// AMD EPYC 9655, one thread, best of five after warm-up, load 157-165. Native 1.808582 s.
// Python MD with NumPy default_rng(20261029) at 240 K and mean velocity removed took 0.872644 s.
// Python history() took 27.23 us and set_history() took 5.88 us before MD.
// The analytic Gaussian sum (Barducci et al., PRL 100, 020603, 2008) has no reference runtime.
#include <utility>
#include <vector>

#include "../md/lj_liquid.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/metadynamics_1d.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"path.metad-history-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Export and restore a 10,000-hill distance history and continue LJ liquid MD",
                  {"metadynamics"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("Metadynamics liquid needs a side in [8,1290]");
    auto checkpoint = liquid::make_liquid(side, 0.0177, false);
    const BigInt steps = s.steps(100);
    auto run = [](cpu::Frame& frame, BigInt count, cpu::bias::Metadynamics1D& bias) {
        cpu::md::MD sim;
        sim.set_units("metal");
        sim.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, .3});
        sim.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
        sim.set_evaluator_ref(bias);
        sim.set_integrator(cpu::md::VelocityVerlet{.001});
        sim.build();
        sim.run(frame, count);
    };
    // Preload a range of distances, then warm the liquid for 32 deposition periods at phase two.
    constexpr int pace = 3;
    constexpr BigInt warm_periods = 32;
    constexpr BigInt target = 10'000;
    constexpr BigInt preloaded = target - warm_periods;
    std::vector<double> centers(preloaded);
    std::vector<double> heights(preloaded);
    for (std::size_t i = 0; i < centers.size(); ++i)
    {
        centers[i] = liquid::kSigma + .01 * static_cast<double>(i % 101);
        heights[i] = .001 / (1 + .005 * static_cast<double>(i));
    }
    cpu::bias::Metadynamics1D seed(std::make_unique<cpu::bias::DistanceCV>(1, 2), .001, .2, 120, 10, pace);
    seed.set_history({std::move(centers),
                      std::move(heights),
                      .2,
                      .001,
                      120,
                      10,
                      pace,
                      preloaded * pace + 2,
                      "distance",
                      {1, 2},
                      "metal"});
    run(checkpoint, warm_periods * pace, seed);
    BigInt calls = 0;
    cpu::Frame work(checkpoint);
    std::size_t hills = 0;
    double energy = 0;
    s.measure({.units = static_cast<double>(steps),
               .unit = "step",
               .run =
                   [&] {
                       cpu::bias::Metadynamics1D bias(std::make_unique<cpu::bias::DistanceCV>(1, 2), .001, .2, 120, 10,
                                                      pace);
                       const auto history = seed.history();
                       calls = history.production_calls();
                       bias.set_history(history);
                       run(work, steps, bias);
                       hills = bias.n_hills();
                       energy = bias.last_bias_energy();
                   },
               .reset = [&] { work = checkpoint; },
               .subtract = {},
               .recorded = {}});
    s.metric("atoms", work.nlocal(), "count");
    s.metric("hills", static_cast<double>(hills), "count");
    s.metric("initial_hills", static_cast<double>(seed.n_hills()), "count");
    s.check_invariant("checkpoint", std::abs(static_cast<double>(seed.n_hills()) - target), 0, "count",
                      "Export exactly 10,000 hills");
    const BigInt expected = (calls - 1 + steps) / pace;
    s.check_invariant("hill-count", std::abs(static_cast<double>(hills) - expected), 0, "count",
                      "One deposit every third call starting at four");
    s.check_invariant("finite", std::isfinite(energy) ? 0 : 1, 0, "flag", "Finite final bias");
}
} // namespace
