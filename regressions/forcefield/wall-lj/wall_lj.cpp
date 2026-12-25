// Public fixed-wall replay. See REFERENCE.md for the input and output order.
#ifdef WALL_LJ_CUDA
#include "atomiverse/cuda/dynamics/fix_wall_lj.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
namespace backend = ATV::cpu;
#endif
#include <deque>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace ATV;

template <class Wall>
void replay(bool dynamics, int count) {
    std::deque<Wall> walls;
    for (int i = 0; i < count; ++i) {
        std::string face;
        double plane, eps, sig, rc;
        std::cin >> face >> plane >> eps >> sig >> rc;
        walls.emplace_back(face.at(0) - 'x', face.substr(1) == "lo" ? -1 : 1,
                           plane, eps, sig, rc);
    }
    int n;
    std::cin >> n;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(32);
    // Match acceleration units to LAMMPS metal (src/update.cpp).
    double mass = 39.948;
    if (dynamics) {
        double ftm2v;
        std::cin >> ftm2v;
        mass *= units::from_style("metal").velocity_impulse(1.0) / ftm2v;
    }
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = mass;
        f.span(kAtom_vx)[i] = f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
        std::cin >> f.span(kAtom_x)[i] >> f.span(kAtom_y)[i]
            >> f.span(kAtom_z)[i];
    }
    if (dynamics) {
        backend::md::MD md;
        md.set_units("metal");
        md.enable_profiling(ProfileLevel::off);
        md.set_integrator(backend::md::VelocityVerlet{0.001});
        // Request the virial on the measured step through the MD demand API.
        md.set_thermo(1, {"pe", "press"});
        for (auto& wall : walls)
            md.on(ATV::md::Phase::post_force).add_ref(wall, 100);
        md.build();
        md.run(f, 1);
    } else {
        backend::Evaluate eval;
        eval.set_units("metal");
        eval.enable_profiling(ProfileLevel::off);
        for (auto& wall : walls)
            eval.on(evaluate::Phase::evaluate).add_ref(wall);
        eval.build();
        eval.run(f);
    }
    std::vector<int> rows(n, -1);
    for (int i = 0; i < n; ++i)
        rows.at(f.span(kAtom_tag)[i] - 1) = i;
    std::cout << '[' << f.meta.get(kEnergy);
    for (int i : rows) {
        if (i < 0)
            throw std::runtime_error("missing tag");
        std::cout << ',' << f.span(kAtom_fx)[i] << ',' << f.span(kAtom_fy)[i]
                  << ',' << f.span(kAtom_fz)[i];
    }
    for (int i = 0; i < 6; ++i)
        std::cout << ',' << f.meta.get(kStress)[i];
    for (auto& wall : walls)
        std::cout << ',' << wall.last_reaction();
    if (dynamics)
        for (auto key :
             {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
            std::cout << ',' << f.span(key)[0];
    std::cout << "]\n";
}

int main() {
    std::cout << std::setprecision(17);
    std::string style, name;
    int count;
    while (std::cin >> style >> name >> count) {
        try {
            if (style == "lj93")
                replay<backend::md::FixWallLJ93>(name == "md", count);
            else if (style == "lj126")
                replay<backend::md::FixWallLJ126>(name == "md", count);
            else
                return 2;
        } catch (const std::runtime_error& e) {
            if (!std::string(e.what()).starts_with(
                    "Particle on or inside fix wall surface"))
                throw;
            std::cout << "\"Particle on or inside fix wall surface\"\n";
        }
    }
}
