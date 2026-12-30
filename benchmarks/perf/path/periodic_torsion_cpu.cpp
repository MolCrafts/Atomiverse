/// @file benchmarks/perf/path/periodic_torsion_cpu.cpp
/// @brief Periodic torsion windows or accumulated hills in a reduced-unit Lennard-Jones liquid.
///
/// atv_perf run --case "path.periodic-dihedral-$kind-cpu" --threads 1 --warmup 0 --repeats 1 --artifacts out
/// Set kind to umbrella or hills. Discard one warm-up round before the five alternating rounds.
/// 50,000 atoms, density 0.8, cutoff 2.5, skin 0.3. Repeat the same start.csv in Python with
/// OMP_NUM_THREADS=1. Time md.run(frame, 100) after 11 steps with 512 windows or 513 steps
/// with one deposit per step after the first (512 to 612 hills).
/// AMD EPYC 9655, one thread, load 127–180. Best of five alternating native / Python / OpenMM 8.6.1.dev-b399af4
/// CPU runs after warm-up (shifted CustomNonbondedForce and periodic CustomTorsionForce, explicit hills).
/// Windows 0.678091 / 0.851755 / 4.156025 s. Hills 0.712280 / 0.708793 / 4.472735 s.
#include <algorithm>
#include <deque>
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
    constexpr bool hills = std::is_same_v<Bias, Metadynamics1D>;
    constexpr int target = 512;
    const int side = s.size(50);
    auto start = component::liquid(side);
    // Keep complete xy layers of the seeded lattice at its original density.
    const int layers = 2 * side / 5;
    const int half = side / 2;
    if (half * half * (layers / 2) < target)
        throw UsageError("512 disjoint torsions need an even --size of at least 24");
    const double length = start.box.cell()(0, 0);
    start.set_nlocal(side * side * layers);
    start.box = cpu::Box::orthorhombic(length, length, length * layers / side);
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
    std::deque<Bias> biases;
    cpu::md::MD md;
    md.set_units("lj");
    md.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
    md.set_evaluator(cpu::PairLJCut{1., 1., component::kLjCutoff});
    for (int w = 0; w < (hills ? 1 : target); ++w)
    {
        // One quartet in each successive 2 x 2 x 2 lattice cube.
        const int j = 2 * (w % half + side * (w / half % half + side * (w / half / half)));
        auto cv = std::make_unique<DihedralCV>(j + side, j, j + 1, j + 1 + side * side);
        md.set_evaluator_ref(biases.emplace_back(std::move(cv), params..., true));
    }
    md.set_integrator(cpu::md::VelocityVerlet{component::kLiquid.dt});
    md.build();
    const auto steps = s.steps(100);
    Timer timer(s, md, frame, steps);
    const auto count = [&]() -> BigInt {
        if constexpr (hills)
        {
            return static_cast<BigInt>(biases.front().n_hills());
        }
        else
        {
            return std::ranges::count_if(md.mounted(), [](const auto& binding) {
                return dynamic_cast<const HarmonicBias*>(binding.component) != nullptr;
            });
        }
    };
    BigInt initial = 0;
    timer.set_reset([&] {
        md.shutdown();
        frame = start;
        md.set_threads(s.threads());
        advance(md, frame, hills ? target + 1 : 11);
        initial = count();
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.check_invariant("nonfinite", component::count_nonfinite(frame), 0., "count", "finite positions and velocities");
    const BigInt final = count();
    s.metric(hills ? "initial_hills" : "initial_windows", initial, "count");
    s.metric(hills ? "final_hills" : "final_windows", final, "count");
    s.check_invariant("initial_count_error", initial - target, 0., "count", "512 windows or preloaded hills");
    s.check_invariant("final_count_error", final - target - (hills ? steps : 0), 0., "count",
                      "fixed windows or one additional hill per step");
}

ATV_PERF_CASE(
    s, {"path.periodic-dihedral-umbrella-cpu", Backend::cpu, Scope::steady_loop, "Periodic torsion window", {"lj"}})
{
    measure<HarmonicBias>(s, 2., -3.);
}

ATV_PERF_CASE(s,
              {"path.periodic-dihedral-hills-cpu", Backend::cpu, Scope::steady_loop, "Periodic torsion hills", {"lj"}})
{
    measure<Metadynamics1D>(s, .1, .75, 1., 10., 1);
}
} // namespace
