/// @brief Time a metal-unit LJ trajectory with aligned RMSD metadynamics.
#include "../core/timer.h"
#include "atomiverse/cpu/bias/metadynamics_1d.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
// atv_perf run --case md.rmsd-metadynamics-cpu --variant short-blocks --size 37
//   --steps 100 --threads 1 --warmup 1 --repeats 1 --json -
// AMD EPYC 9655, 50,653 atoms, best of five alternating rounds, 7662a33a89 → 1392a02013.
// short-blocks 0.918628 → 0.813567 s, rmsd 0.590954 → 0.524968 s.
// Python MD.run on 50,000 atoms in harmonic dimers with 32 distance biases, same CPU and thread count:
// 500 × 1 step 5.907449 → 5.317145 s, 1 × 500 steps 0.345253 → 0.282824 s. See the perf README.
// The deposition schedule is a closed form with no reference runtime.
ATV_PERF_CASE(s, {"md.rmsd-metadynamics-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Velocity Verlet MD with an LJ liquid and well-tempered RMSD hills",
                  {"rmsd", "short-blocks"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("RMSD liquid needs a side in [8,1290]");
    const auto initial = liquid::make_liquid(side, 0.0177, false);
    // Leave a quarter of the box on either side to keep the selected atoms whole.
    const int margin = side / 4;
    const int width = side - 2 * margin;
    cpu::Frame reference(width * width * width);
    int row = 0;
    for (int i = margin; i < side - margin; ++i)
    {
        for (int j = margin; j < side - margin; ++j)
        {
            for (int k = margin; k < side - margin; ++k, ++row)
            {
                const int index = (i * side + j) * side + k;
                reference.span(kAtom_tag)[row] = initial.span(kAtom_tag)[index];
                for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                    reference.span(key)[row] = initial.span(key)[index];
            }
        }
    }
    cpu::bias::Metadynamics1D bias(std::make_unique<cpu::bias::RmsdCV>(reference), .1, .25, 300, 10, 2);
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
    auto reset = [&] {
        // Changing Frame identity starts a fresh history. Exclude setup from the sample.
        sim.run(restart, 0);
        frame = initial;
        sim.run(frame, 0);
    };
    if (s.variant() == "short-blocks")
    {
        s.set_timed("driver", sim.plan().node_name(), "");
        s.instrument(sim);
        Measurement sample;
        sample.units = static_cast<double>(steps);
        sample.unit = "step";
        sample.reset = reset;
        sample.run = [&] {
            for (BigInt i = 0; i < steps; ++i)
                atv_perf::advance(sim, frame, 1);
        };
        s.warmup([&] {
            reset();
            sample.run();
        });
        s.measure(sample);
        s.attach(sim);
    }
    else
    {
        Timer timer(s, sim, frame, steps);
        timer.set_reset(reset);
        timer.warmup();
        timer.measure();
    }
    s.metric("atoms", initial.nlocal(), "count");
    s.metric("selected", row, "count");
    s.metric("hills", static_cast<double>(bias.n_hills()), "count");
    const BigInt expected = (steps - 1) / 2;
    s.check_invariant("hill-count", std::abs(static_cast<double>(bias.n_hills()) - expected), 0, "count",
                      "One hill on every odd step from step three");
    s.check_invariant("finite", std::isfinite(bias.last_bias_energy()) ? 0 : 1, 0, "flag", "Finite final bias");
}
} // namespace
