// Public LJ-unit dimer client for tools/lammps_oracle/inputs/dpd/in.dimer.
#include <cmath>
#include <cstdio>
#include <string_view>

#ifdef DPD_CUDA
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_dpd.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_dpd.h"
namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif

using namespace ATV;

namespace {
void sample(const char* key, double x, double end, double gamma,
            bool typed = false, bool moving = true, int draws = 1) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    // Reverse the periodic dimer's rows, retaining the deck's tags.
    for (int i = 0; i < 2; ++i) {
        const int j = typed ? 1 - i : i;
        f.span(kAtom_tag)[i] = j + 1;
        f.span(kAtom_type)[i] = typed ? j : 0;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = j ? end : x;
        f.span(kAtom_y)[i] = 4 + (x == 0 ? 0 : 0.5 * j);
        f.span(kAtom_z)[i] = 4 + (x == 0 ? 0 : 0.25 * j);
        f.span(kAtom_vx)[i] = moving && !j ? 0.25 : 0;
        f.span(kAtom_vy)[i] = moving && !j ? -0.125 : 0;
        f.span(kAtom_vz)[i] = moving && !j ? 0.5 : 0;
    }
    const std::vector<std::vector<double>> matrix{{25, 17}, {17, 25}};
    const auto install = [&](auto& driver, auto& pair, auto& list) {
        driver.set_units("lj");
        driver.enable_profiling(ProfileLevel::off);
        driver.set_neighbor_ref(list);
        driver.set_evaluator_ref(pair);
    };
    backend::PairDpd pair =
        typed ? backend::PairDpd(matrix, gamma, 1, 2.5, 0.005, 37291)
              : backend::PairDpd(25, gamma, 1, 2.5, 0.005, 37291);
    List list{2.5, 0.3};
    backend::Evaluate eval;
    install(eval, pair, list);
    eval.build();
    for (int step = 0; step < draws; ++step) {
        pair.set_step(step);
        eval.run(f);
        std::printf("{\"%s\":[%.17g", key, f.meta.get(kEnergy));
        for (int tag : {1, 2}) {
            const int i = f.span(kAtom_tag)[0] == tag ? 0 : 1;
            std::printf(",%.17g,%.17g,%.17g", f.span(kAtom_fx)[i],
                        f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]);
        }
        for (int k = 0; k < 6; ++k)
            std::printf(",%.17g", f.meta.get(kStress)[k]);
        std::puts("]}");
    }
    if (gamma == 0 || draws > 1 || x == 0 || !moving)
        return;
    for (double dt : {0.005, 0.02}) {
        auto trajectory = f;
        backend::PairDpd thermostat =
            typed ? backend::PairDpd(matrix, gamma, 1, 2.5, dt, 37291)
                  : backend::PairDpd(25, gamma, 1, 2.5, dt, 37291);
        // Small skin forces rebuilds for the periodic pair. The other
        // dimer must refresh velocities while reusing its original tiles.
        List neighbors{2.5, typed ? 0.01 : 0.3};
        backend::md::MD md;
        install(md, thermostat, neighbors);
        thermostat.set_step(typed ? 17 : 0);
        md.set_integrator(backend::md::VelocityVerlet{0.005});
        md.build();
        md.run(trajectory, 8);
#ifdef DPD_CUDA
        const int builds = neighbors.rebuild_count();
        if (typed ? builds < 2 : builds != 1)
            throw std::runtime_error("unexpected dimer neighbor rebuild count");
#endif
        std::printf("{\"%s-md-%g\":[%.17g", key, dt,
                    trajectory.meta.get(kEnergy));
        for (int tag : {1, 2}) {
            const int i = trajectory.span(kAtom_tag)[0] == tag ? 0 : 1;
            std::printf(
                ",%.17g,%.17g,%.17g,%.17g,%.17g,%.17g",
                trajectory.span(kAtom_x)[i], trajectory.span(kAtom_y)[i],
                trajectory.span(kAtom_z)[i], trajectory.span(kAtom_vx)[i],
                trajectory.span(kAtom_vy)[i], trajectory.span(kAtom_vz)[i]);
        }
        std::puts("]}");
#ifdef DPD_CUDA
        if (!typed && dt == 0.005) {
            // Reuse the captured steps with a new stream. A fresh driver
            // starts at step zero, eight draws behind the live driver.
            auto restarted = trajectory;
            thermostat.set_step(31);
            md.run(trajectory, 8);
            backend::PairDpd shifted{25, gamma, 1, 2.5, dt, 37291};
            shifted.set_step(31 + 8);
            List fresh_list{2.5, 0.3};
            backend::md::MD fresh;
            install(fresh, shifted, fresh_list);
            fresh.set_integrator(backend::md::VelocityVerlet{0.005});
            fresh.build();
            fresh.run(restarted, 8);
            for (auto field :
                 {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
                for (int i = 0; i < 2; ++i) {
                    const double ref = restarted.span(field)[i];
                    if (!(std::abs(trajectory.span(field)[i] - ref)
                          <= 1e-9 * std::abs(ref)))
                        throw std::runtime_error("DPD stream restart mismatch");
                }
        }
#endif
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "draws") {
        sample("thermal", 4, 4.75, 4.5, false, true, 65536);
        return 0;
    }
    sample("scalar", 4, 4.75, 0);
    sample("image", 11.75, 0.5, 0, true);
    sample("drag", 11.75, 0.5, 4.5, true);
    sample("stationary", 11.75, 0.5, 4.5, true, false);
    sample("overlap", 0, 5e-11, 4.5);
    sample("epsilon", 0, 1e-10, 0);
    sample("cutoff", 0, 2.5, 0);
    sample("thermal", 4, 4.75, 4.5);
}
