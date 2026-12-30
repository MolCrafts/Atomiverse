/// @brief Time a metal-unit LJ trajectory with fixed-width distance OPES.
#include "../core/timer.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/opes_1d.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
ATV_PERF_CASE(s, {"md.opes-1d-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Velocity Verlet MD with an LJ liquid and fixed-width distance OPES",
                  {"opes"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("OPES liquid needs a side in [8,1290]");
    const auto initial = liquid::make_liquid(side, 0.0177, false);
    cpu::bias::OPES1D bias(std::make_unique<cpu::bias::DistanceCV>(1, 2), .25, 300, .25, 10, 2);
    cpu::Frame frame(initial);
    cpu::Frame restart(initial);
    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 2.});
    sim.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
    sim.set_evaluator_ref(bias);
    sim.set_integrator(cpu::md::VelocityVerlet{.001});
    sim.build();
    const BigInt steps = s.steps(100);
    Timer timer(s, sim, frame, steps);
    timer.set_reset([&] {
        // Changing Frame identity starts a fresh history. Exclude setup from the sample.
        sim.run(restart, 0);
        frame = initial;
        sim.run(frame, 0);
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", initial.nlocal(), "count");
    s.metric("kernels", static_cast<double>(bias.n_kernels()), "count");
    const BigInt expected = (steps - 1) / 2;
    s.check_invariant("kernel-count", std::abs(static_cast<double>(bias.n_kernels()) - expected), 0, "count",
                      "One kernel on every odd step from step three");
    const double z = bias.normalization();
    s.check_invariant("normalization", std::isfinite(z) && (expected ? z > 0 : z == 0) ? 0 : 1, 0, "flag",
                      "Positive finite mean density after deposition");
    s.check_invariant("finite", std::isfinite(bias.last_bias_energy()) ? 0 : 1, 0, "flag", "Finite final bias");
}
} // namespace
