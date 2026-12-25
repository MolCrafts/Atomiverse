// Read id, k, x, r0, vx and steps from each LAMMPS record in that order.
#include "observables.h"
#include <iostream>
#include <string>
#ifdef SMALL_FORCE_CUDA
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/potentials/angle_cosine.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/potentials/angle_cosine.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
namespace backend = ATV::cpu;
#endif

int main() {
    using namespace ATV;
    std::string name;
    double k, x, r0, vx;
    BigInt steps;
    while (std::cin >> name) {
        if (!(std::cin >> k >> x >> r0 >> vx >> steps))
            return 2;
        cpu::Frame f(3);
        f.box = cpu::Box::cubic(40);
        for (int i = 0; i < 3; ++i) {
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_type)[i] = 0;
            f.span(kAtom_mass)[i] = 1e30;
            f.span(kAtom_x)[i] = i == 0 ? x : 4;
            f.span(kAtom_y)[i] = i == 2 ? 5 : 4;
            f.span(kAtom_z)[i] = 4;
            f.span(kAtom_vx)[i] = i == 0 ? vx : 0;
        }
        f.clear_tag_index();
        f.rebuild_tag_index(0, 3);
        f.add_bond(0, 1, 0);
        f.add_angle(0, 1, 2, 0);
        backend::md::MD sim;
        sim.set_units("metal");
        sim.enable_profiling(ProfileLevel::off);
        sim.set_integrator(backend::md::VelocityVerlet{0.001});
        sim.set_evaluator(backend::BondHarmonic{{k}, {r0}});
        sim.set_evaluator(backend::AngleCosine{{k}});
        sim.set_respa(md::Respa({2}).set_level(md::RespaTerm::angle, 2));
        sim.set_thermo(1, {"pe", "press"});
        sim.build();
        try {
            sim.run(f, steps);
            print_observables(f, name.c_str(), "metal");
        } catch (const std::runtime_error& error) {
            const std::string message = error.what();
            if (message.find("CUDA force fault: a fixed-point force sum "
                             "exceeded its range")
                    != 0
                || message.find("atom tag 1,") == std::string::npos
                || message.find(name == "cross" ? "step 2." : "step 0.")
                       == std::string::npos)
                throw;
            std::cerr << name << " " << message << '\n';
            std::cout << "{\"id\":\"" << name << "\",\"overflow_tag\":1}\n";
        }
    }
}
