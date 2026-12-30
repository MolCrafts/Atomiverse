/// @brief Time a metal-unit LJ trajectory with joint metadynamics.
#include "../core/timer.h"
#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/metadynamics.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"
#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;
ATV_PERF_CASE(s, {"md.metad-multi-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Velocity Verlet MD with an LJ liquid and joint metadynamics",
                  {"metadynamics", "two-distances"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("Metadynamics liquid needs a side in [8,1290]");
    const auto initial = liquid::make_liquid(side, 0.0177, false);
    std::vector<std::unique_ptr<cpu::bias::CollectiveVariable>> cvs;
    const bool two_distances = s.variant() == "two-distances";
    std::vector<double> widths;
    cvs.push_back(std::make_unique<cpu::bias::DistanceCV>(1, 2));
    if (two_distances)
        cvs.push_back(std::make_unique<cpu::bias::DistanceCV>(2, 2 + side));
    cvs.push_back(std::make_unique<cpu::bias::AngleCV>(1, 2, 2 + side));
    if (two_distances)
    {
        widths = {.5, .5, std::numbers::pi / 6};
    }
    else
    {
        cvs.push_back(std::make_unique<cpu::bias::DihedralCV>(1, 2, 2 + side, 2 + side + side * side));
        widths = {.5, std::numbers::pi / 6, std::numbers::pi / 3};
    }
    cpu::bias::Metadynamics bias(std::move(cvs), .1, std::move(widths), 300, 10, 2);
    cpu::Frame frame(initial);
    cpu::Frame restart(initial);
    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 2.});
    sim.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
    sim.set_evaluator_ref(bias);
    sim.set_integrator(cpu::md::VelocityVerlet{.001});
    sim.build();
    const BigInt steps = s.steps(two_distances ? 1001 : 100);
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
    s.metric("hills", static_cast<double>(bias.n_hills()), "count");
    const BigInt expected = (steps - 1) / 2;
    s.check_invariant("hill-count", std::abs(static_cast<double>(bias.n_hills()) - expected), 0, "count",
                      "One hill on every odd step from step three");
    s.check_invariant("finite",
                      std::isfinite(bias.last_bias_energy()) && std::isfinite(frame.meta.get(kEnergy)) ? 0 : 1, 0,
                      "flag", "Finite final bias and total potential");
}
} // namespace
