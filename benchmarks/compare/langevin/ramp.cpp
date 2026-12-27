// ramp.py supplies one sequence of run lengths and LAMMPS targets per line.
#include <iostream>
#include <sstream>
#include <string>
#ifdef __CUDACC__
#include "atomiverse/cuda/dynamics/fix_langevin.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
namespace backend = ATV::cpu;
#endif

int main() {
    using namespace ATV;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string style;
        double start, stop;
        if (!(in >> style >> start >> stop))
            return 2;
        cpu::Frame frame(1);
        frame.box = cpu::Box::cubic(16);
        frame.span(kAtom_tag)[0] = 1;
        frame.span(kAtom_type)[0] = 0;
        frame.span(kAtom_mass)[0] = 1;
        backend::md::FixLangevin bath(start, stop, 1, .004, 1327);
        bath.set_run_span(0, 8);
        backend::md::MD md;
        md.enable_profiling(ProfileLevel::off);
        md.set_units("lj");
        md.set_integrator(backend::md::VelocityVerlet{.004});
        if (style == "respa")
            md.set_respa(ATV::md::Respa({4}));
        md.set_thermostat_ref(bath);
        md.build();
        int steps;
        double expected;
        while (in >> steps >> expected) {
            if (md.run(frame, steps) != steps || bath.T_target() != expected) {
                std::cerr << line << " after run " << steps << " expected "
                          << expected << " got " << bath.T_target() << '\n';
                return 1;
            }
        }
    }
}
