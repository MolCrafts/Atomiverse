// Public metal-unit replay of tools/lammps_oracle/pin_qeq.py.
#include <array>
#include <cstdio>
#include <stdexcept>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/qeq.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cpu/units/frame.h"

#ifdef QEQ_CUDA
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/qeq.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_coul_soft.cuh"
namespace backend = ATV::cuda;
#else
namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif

int main() {
    using namespace ATV;
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(40);
    constexpr double x[] = {20, 20, 20.943, 19.057};
    constexpr double z[] = {20, 21.205, 19.412, 19.412};
    constexpr double mass[] = {12.011, 15.999, 1.008, 1.008};
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i < 2 ? i + 1 : 3;
        f.span(kAtom_mass)[i] = mass[i];
        f.span(kAtom_charge)[i] = 0;
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_y)[i] = 20;
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_vx)[i] = i == 2 ? 300000 : 0;
        f.span(kAtom_vy)[i] = i == 2 ? -200000 : 0;
        f.span(kAtom_vz)[i] = i == 2 ? 100000 : 0;
    }
    const double k = units::from_style("metal").coulomb_constant();
    backend::md::QEq qeq(10);
    qeq.set_type(1, k * 5.343, k * 10.126)
        .set_type(2, k * 8.741, k * 13.364)
        .set_type(3, k * 4.528, k * 13.8904);
#ifdef QEQ_CUDA
    // Displacement is 0.0374 Å per step. Rebuild on the second drift.
    backend::NeighborList list{10, 0.1};
#else
    List list{10, 2, 2, 0, false};
#endif
    backend::md::MD sim;
    sim.enable_profiling(ProfileLevel::off);
    sim.set_units("metal");
    sim.set_neighbor_ref(list);
    sim.set_integrator(backend::md::VelocityVerlet{1e-7});
#ifdef QEQ_CUDA
    sim.set_evaluator(backend::PairCoulSoft{10, 1});
#else
    sim.set_evaluator(backend::PairCoulCut{10});
#endif
    sim.on(md::Phase::pre_force).add_ref(qeq, -50);
    sim.set_thermo(1, {"pe", "press"});
    sim.build();
    for (int step = 0; step <= 2; ++step) {
        sim.run(f, step == 0 ? 0 : 1);
        std::array<int, 4> rows{-1, -1, -1, -1};
        for (int i = 0; i < f.nlocal(); ++i)
            rows.at(f.span(kAtom_tag)[i] - 1) = i;
        double pair = f.meta.get(kEnergy);
#ifdef QEQ_CUDA
        const int builds = list.rebuild_count();
        // At lambda=1 the only difference is the constant energy shift
        // per pair. All six pairs are inside the cutoff throughout.
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < i; ++j)
                pair +=
                    k * f.span(kAtom_charge)[i] * f.span(kAtom_charge)[j] / 10;
#else
        const int builds = list.n_rebuilds();
#endif
        std::printf("{\"step\":%d,\"builds\":%d,\"K\":%.17g,\"objective\":%."
                    "17g,\"epair\":%.17g,\"q\":[",
                    step, builds, k, qeq.qeq_energy(), pair);
        for (int i : rows) {
            if (i < 0)
                throw std::runtime_error("Missing tag");
            std::printf("%.17g%s", f.span(kAtom_charge)[i],
                        i == rows.back() ? "" : ",");
        }
        for (bool force : {false, true}) {
            std::printf("],\"%s\":[", force ? "f" : "x");
            for (int i : rows)
                std::printf("%.17g,%.17g,%.17g%s",
                            force ? f.span(kAtom_fx)[i] : f.span(kAtom_x)[i],
                            force ? f.span(kAtom_fy)[i] : f.span(kAtom_y)[i],
                            force ? f.span(kAtom_fz)[i] : f.span(kAtom_z)[i],
                            i == rows.back() ? "" : ",");
        }
        std::printf("],\"virial\":[");
        for (int i = 0; i < 6; ++i)
            std::printf("%.17g%s", f.meta.get(kStress)[i], i == 5 ? "" : ",");
        std::puts("]}");
    }
}
