/// @brief Replay a finite distance deck through public MD. See REFERENCE.md.
#include <iomanip>
#include <iostream>
#include <memory>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/metadynamics_1d.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"

int main() {
    using namespace ATV;
    double gamma;
    int pace, samples;
    while (std::cin >> gamma >> pace >> samples) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(20);
        for (int i = 0; i < 2; ++i) {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_x)[i] = f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 4;
            f.span(kAtom_vx)[i] = f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
        }
        cpu::bias::Metadynamics1D bias(
            std::make_unique<cpu::bias::DistanceCV>(1, 2), 0.1, 0.2, 300, gamma,
            pace);
        cpu::md::MD md;
        md.set_units("metal");
        md.set_integrator(cpu::md::VelocityVerlet{0.0});
        md.set_evaluator_ref(bias);
        md.build();
        for (int j = 0; j < samples; ++j) {
            double x, y, z;
            if (!(std::cin >> x >> y >> z))
                return 1;
            f.span(kAtom_x)[1] = 4 + x;
            f.span(kAtom_y)[1] = 4 + y;
            f.span(kAtom_z)[1] = 4 + z;
            md.run(f, 1);
            std::cout << std::setprecision(17) << "sample " << bias.n_hills()
                      << ' ' << bias.last_cv() << ' ' << bias.last_bias_energy()
                      << ' ' << f.meta.get(kEnergy);
            for (int i = 0; i < 2; ++i)
                std::cout << ' ' << f.span(kAtom_fx)[i] << ' '
                          << f.span(kAtom_fy)[i] << ' ' << f.span(kAtom_fz)[i];
            for (double w : f.meta.get(kStress))
                std::cout << ' ' << w;
            std::cout << '\n';
        }
    }
}
