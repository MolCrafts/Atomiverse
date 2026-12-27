// One force-free LINCS step. Input and output rows follow ascending atom tag.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/dynamics/fix_lincs.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#ifdef __CUDACC__
#include "atomiverse/cuda/dynamics/fix_lincs.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

#endif

using namespace ATV;

template <class Driver, class Neighbor, class Pair, class Verlet, class Lincs>
void run() {
    int n, count, order, steps;
    double dt;
    std::cin >> n >> count >> dt >> order >> steps;
    constexpr double box = 16;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(box);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 0;
        std::cin >> f.span(kAtom_mass)[i] >> f.span(kAtom_x)[i]
            >> f.span(kAtom_y)[i] >> f.span(kAtom_z)[i] >> f.span(kAtom_vx)[i]
            >> f.span(kAtom_vy)[i] >> f.span(kAtom_vz)[i];
        auto& x = f.span(kAtom_x)[i];
        const int image = static_cast<int>(std::floor(x / box));
        f.span(kAtom_image)(i, 0) = image;
        x -= box * image;
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    Lincs fix{dt, 1e-12, 500, order};
    for (int k = 0; k < count; ++k) {
        int i, j, center;
        double d;
        std::cin >> i >> j >> center >> d;
        if (center) {
            f.add_angle(i, center, j, k);
            fix.constrain_angle(k, d);
        } else {
            f.add_bond(i, j, k);
            fix.constrain_bond(k, d);
        }
    }
    f.build_special_list();
    Driver sim;
    sim.set_units("lj");
    sim.set_neighbor(Neighbor{2.5, .3});
    sim.set_evaluator(Pair{0., 1., 2.5});
    sim.set_integrator(Verlet{dt});
    sim.set_observer(std::move(fix));
    sim.set_thermo(1, {"pe", "press"});
    sim.build();
    if (sim.run(f, steps) != steps)
        throw std::runtime_error("short LINCS run");
    std::cout << std::setprecision(17) << f.meta.get(kEnergy);
    for (double w : f.meta.get(kStress))
        std::cout << ' ' << w;
    std::cout << '\n';
    const auto* tags = f.span(kAtom_tag).data();
    for (int tag = 1; tag <= n; ++tag) {
        const auto i = std::find(tags, tags + n, tag) - tags;
        if (i == n)
            throw std::runtime_error("missing LINCS atom");
        std::cout << f.span(kAtom_x)[i] + box * f.span(kAtom_image)(i, 0) << ' '
                  << f.span(kAtom_y)[i] << ' ' << f.span(kAtom_z)[i] << ' '
                  << f.span(kAtom_vx)[i] << ' ' << f.span(kAtom_vy)[i] << ' '
                  << f.span(kAtom_vz)[i] << ' ' << f.span(kAtom_fx)[i] << ' '
                  << f.span(kAtom_fy)[i] << ' ' << f.span(kAtom_fz)[i] << '\n';
    }
}

int main() {
    log_init({.console = false});
    report_logger().set_level(spdlog::level::off);
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
#ifdef __CUDACC__
    run<cuda::md::MD, cuda::NeighborList, cuda::PairLJCut,
        cuda::md::VelocityVerlet, cuda::md::FixLincs>();
#else
    run<cpu::md::MD, cpu::md::NeighborList<>, cpu::PairLJCut,
        cpu::md::VelocityVerlet, cpu::md::FixLincs>();
#endif
}
