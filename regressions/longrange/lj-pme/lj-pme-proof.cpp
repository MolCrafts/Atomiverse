// Public LJ-PME replay. See REFERENCE.md for the record format.
#include "atomiverse/core/log.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/dynamics/deform.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/longrange/lj_pme.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
namespace backend = ATV::cuda;
using List = backend::NeighborList;
#else
#include "atomiverse/cpu/dynamics/deform.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/lj_pme.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
namespace backend = ATV::cpu;
using List = backend::md::NeighborList<>;
#endif
#include <iomanip>
#include <iostream>

using namespace ATV;
int main() {
    log_init({.console = false});
    report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    std::string name, rule, mode;
    while (std::cin >> name >> rule >> mode) {
        std::array<int, 3> mesh;
        double cutoff, alpha, x, y, z;
        int order, n;
        std::cin >> cutoff >> alpha >> order >> mesh[0] >> mesh[1] >> mesh[2]
            >> x >> y >> z >> n;
        if (!std::cin || n < 4)
            throw std::runtime_error("Invalid setup");
        cpu::Frame f(n);
        f.box = cpu::Box::orthorhombic(x, y, z);
        for (int i = 0; i < n; ++i) {
            if (!(std::cin >> f.span(kAtom_type)[i] >> f.span(kAtom_x)[i]
                  >> f.span(kAtom_y)[i] >> f.span(kAtom_z)[i]))
                throw std::runtime_error("Missing site");
            --f.span(kAtom_type)[i];
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_mass)[i] = 1;
        }
        f.clear_tag_index();
        f.rebuild_tag_index(0, n);
        for (int i = 1; i <= 3; ++i)
            f.add_bond(i, i + 1, 0);
        f.build_special_list();
        auto snapshot = [&](int step) {
            std::vector<int> rows(n);
            for (int i = 0; i < n; ++i)
                rows.at(f.span(kAtom_tag)[i] - 1) = i;
            std::cout << name << ' ' << mode << ' ' << step << ' '
                      << f.meta.get(kEnergy);
            for (int i : rows)
                std::cout << ' ' << f.span(kAtom_fx)[i] << ' '
                          << f.span(kAtom_fy)[i] << ' ' << f.span(kAtom_fz)[i];
            for (int j = 0; j < 6; ++j)
                std::cout << ' ' << f.meta.get(kStress)[j];
            for (int j = 0; j < 3; ++j)
                std::cout << ' ' << f.box.length(j);
            for (int i : rows)
                std::cout << ' ' << f.span(kAtom_type)[i] + 1 << ' '
                          << f.span(kAtom_x)[i] << ' ' << f.span(kAtom_y)[i]
                          << ' ' << f.span(kAtom_z)[i];
            std::cout << std::endl;
        };
        std::vector<LJTypeCoeff> rows = {{0, 0, .7, 1.1}, {1, 1, 1.3, .95}};
        if (name == "seven")
            for (int i = 3; i <= 7; ++i)
                rows.push_back({i - 1, i - 1, i / 5., 1 + i / 100.});
        if (rule == "explicit")
            rows.push_back({0, 1, 1.6, 1.05});
        using namespace longrange;
        auto configure = [&](auto& driver) {
            driver.set_units("lj");
            driver.set_neighbor(List{cutoff, .3});
            driver.set_evaluator(backend::PairLJPME{
                rows,
                cutoff,
                alpha,
                mesh,
                order,
                rule == "geometric" ? LJMix::geometric : LJMix::arithmetic,
                mode == "real"         ? LJPart::real
                : mode == "reciprocal" ? LJPart::reciprocal
                                       : LJPart::full,
                {0, 0, .5}});
        };
        if (mode == "live") {
            backend::md::MD sim;
            configure(sim);
            sim.set_integrator(backend::md::VelocityVerlet{.001});
            sim.set_thermo(1, {"pe", "press"});
            using Deform = backend::md::Deform;
            sim.on(md::Phase::initial_integrate)
                .add(Deform{Deform::Mode::erate, 1., .001}, 200);
            sim.build();
            for (int step = 0; step <= 2; ++step) {
                int count = step ? 1 : 0;
                if (sim.run(f, count) != count)
                    throw std::runtime_error("Early stop");
                snapshot(step);
            }
        } else {
            backend::Evaluate eval;
            configure(eval);
            eval.build();
            eval.run(f);
            snapshot(0);
        }
    }
}
