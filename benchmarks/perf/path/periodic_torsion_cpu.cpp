/// @file benchmarks/perf/path/periodic_torsion_cpu.cpp
/// @brief One periodic torsion in a reduced-unit Lennard-Jones liquid.
///
/// atv_perf run --case 'path.periodic-dihedral-*-cpu' --threads 1 --warmup 1 --repeats 5 --artifacts out
/// 46,656 atoms, density 0.8, cutoff 2.5, skin 0.3. Repeat the same start.csv in Python with
/// OMP_NUM_THREADS=1, md.run(frame, 11) then time md.run(frame, 100). Hills grow from 1 to 11.
/// AMD EPYC 9655, one thread, load average 130–146. Best of five after one warm-up, native / Python
/// window 0.979122 / 1.046312 s, hills 0.922514 / 0.911294 s. Closed-form reference has no runtime.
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

template <class Bias, class... Params>
void measure(Session& s, Params... params)
{
    const int side = s.size(36);
    const auto start = component::liquid(side);
    Bias bias(std::make_unique<DihedralCV>(side, 0, 1, 1 + side * side), params..., true);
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
        const BigInt expected = 1 + steps / 10;
        s.check_invariant("hill_count_error", static_cast<double>(bias.n_hills()) - static_cast<double>(expected), 0.,
                          "count", "one initial hill and one per ten production steps");
    }
}

ATV_PERF_CASE(
    s, {"path.periodic-dihedral-umbrella-cpu", Backend::cpu, Scope::steady_loop, "Periodic torsion window", {"lj"}})
{
    measure<HarmonicBias>(s, 2., -3.);
}

ATV_PERF_CASE(s,
              {"path.periodic-dihedral-hills-cpu", Backend::cpu, Scope::steady_loop, "Periodic torsion hills", {"lj"}})
{
    measure<Metadynamics1D>(s, .1, .75, 1., 10., 10);
}
} // namespace
