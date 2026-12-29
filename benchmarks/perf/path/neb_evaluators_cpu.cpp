#include "../md/lj_liquid.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/internal/image_forces.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::liquid;

// atv_perf run --case path.neb-evaluators-cpu --size 37 --threads 1 --warmup 1 --repeats 5
// Five images of liquid argon, 0.0177 atoms/Å³. Melt outside the timed
// interval, then displace along the velocities in continuous coordinates.
// AMD EPYC 9655, one thread, 50,653 atoms per image, load average 155.
// Best of five after one warmup: 0.37348 s native, 0.32826 s for Python
// band.run(start, 5) on the same liquid protocol (independent velocities).
// The barrier and projected-force references are closed forms.
ATV_PERF_CASE(s, {"path.neb-evaluators-cpu", Backend::cpu, Scope::warm_e2e, "Climbing band with LJ lists", {"lj"}})
{
    auto start = make_liquid(s.size(37), .0177, false);
    {
        cpu::md::MD melt;
        melt.set_units("metal");
        melt.set_threads(s.threads());
        melt.set_integrator(cpu::md::VelocityVerlet{.002});
        melt.set_neighbor(cpu::NeighborList<>{kCutoff, .3});
        melt.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
        melt.build();
        melt.run(start, 100);
    }
    auto end = start;
    for (int i = 0; i < end.nlocal(); ++i)
    {
        end.span(kAtom_x)[i] += .02 * start.span(kAtom_vx)[i];
        end.span(kAtom_y)[i] += .02 * start.span(kAtom_vy)[i];
        end.span(kAtom_z)[i] += .02 * start.span(kAtom_vz)[i];
    }
    constexpr int count = 5;
    cpu::LinearInterpolation expansion(std::move(end), count);
    BigInt updates = 0;
    auto run = [&] {
        cpu::Frame peak = start;
        std::array<cpu::path::internal::StaticForces, count> images;
        std::array<cpu::path::internal::StaticForces*, count> passes{};
        for (int i = 0; i < count; ++i)
        {
            images[i].set_units("metal");
            images[i].set_threads(s.threads());
            images[i].set_neighbor(cpu::NeighborList<>{kCutoff, .3});
            images[i].set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
            passes[i] = &images[i];
        }
        cpu::path::internal::ImageForces forces(passes);
        cpu::path::BandLBFGS optimizer(8, .05, 1e-10);
        cpu::PathDriver driver;
        driver.set_units("metal");
        driver.set_threads(s.threads());
        driver.on(path::Phase::force).add_ref(forces);
        driver.on(path::Phase::couple).add(cpu::path::NebCoupling(2, true, 2));
        driver.on(path::Phase::search_direction).add_ref(optimizer);
        driver.on(path::Phase::convergence_check).add_ref(optimizer);
        driver.build();
        updates = driver.run(peak, expansion, 5);
        if (!std::isfinite(optimizer.max_force()))
            throw std::runtime_error("NEB: nonfinite projected force");
    };
    s.warmup(run);
    s.measure(5, "update", run);
    s.metric("atoms", start.nlocal(), "count");
    s.metric("images", count, "count");
    s.check_invariant("budget", updates - 5, 0, "count", "Five band updates");
}
} // namespace
