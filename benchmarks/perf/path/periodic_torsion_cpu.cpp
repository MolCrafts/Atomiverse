/// @file benchmarks/perf/path/periodic_torsion_cpu.cpp
/// @brief One periodic torsion in a reduced-unit Lennard-Jones liquid.
#include <iomanip>
#include <memory>
#include <ostream>

#include "../components/host.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/bias/metadynamics_1d.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
using namespace cpu::bias;

template <class Bias>
void measure(Session& s, Bias& bias)
{
    const auto start = component::liquid(s.size(36));
    // Export the seeded positions and thermal velocities for an identical Python run.
    s.artifact("start.csv", [&](std::ostream& out) {
        out << std::setprecision(17) << "tag,x,y,z,vx,vy,vz\n";
        for (int i = 0; i < start.nlocal(); ++i)
        {
            out << start.span(kAtom_tag)[i];
            for (const auto& key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
                out << ',' << start.span(key)[i];
            out << '\n';
        }
    });
    cpu::Frame frame = start;
    cpu::md::MD md;
    md.set_units("lj");
    md.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
    md.set_evaluator(cpu::PairLJCut{1., 1., component::kLjCutoff});
    md.set_evaluator_ref(bias);
    md.set_integrator(cpu::md::VelocityVerlet{component::kLiquid.dt});
    md.build();
    const auto steps = s.steps(100);
    Timer timer(s, md, frame, steps);
    timer.set_reset([&] {
        md.shutdown();
        frame = start;
        md.set_threads(s.threads());
        advance(md, frame, 11); // One hill on call 11, identical history for every sample.
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.check_invariant("nonfinite", component::count_nonfinite(frame), 0., "count", "finite positions and velocities");
    if constexpr (std::is_same_v<Bias, Metadynamics1D>)
    {
        s.metric("hills", bias.n_hills(), "count");
        s.check_invariant("hill_count_error", static_cast<double>(bias.n_hills()) - (1 + steps / 10), 0., "count",
                          "one initial hill and one per ten production steps");
    }
}

ATV_PERF_CASE(s,
              {"path.periodic-dihedral-umbrella-cpu", Backend::cpu, Scope::warm_e2e, "Periodic torsion window", {"lj"}})
{
    const int side = s.size(36);
    HarmonicBias bias(std::make_unique<DihedralCV>(side, 0, 1, 1 + side * side), 2., -3., true);
    measure(s, bias);
}

ATV_PERF_CASE(s, {"path.periodic-dihedral-hills-cpu", Backend::cpu, Scope::warm_e2e, "Periodic torsion hills", {"lj"}})
{
    const int side = s.size(36);
    Metadynamics1D bias(std::make_unique<DihedralCV>(side, 0, 1, 1 + side * side), .1, .75, 1., 10., 10, true);
    measure(s, bias);
}
} // namespace
