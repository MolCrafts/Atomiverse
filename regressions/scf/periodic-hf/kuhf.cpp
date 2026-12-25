/// @brief Public KUHF comparison with the PySCF pins in REFERENCE.md.
#include <array>
#include <cmath>
#include <cstdio>
#include <utility>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/kuhf.h"

int main() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(4 * units::kBohrInAngstrom);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 0;
        frame.span(kAtom_z)[i] = i * 1.4 * units::kBohrInAngstrom;
    }
    struct Pin {
        std::array<int, 3> mesh;
        int alpha, beta;
        double total;
    };
    constexpr Pin cases[] = {
        {{2, 1, 1}, 3, 1, -0.7658470471886611},
        {{1, 1, 2}, 3, 1, -1.1939239018247187},
        {{2, 1, 1}, 2, 2, -1.4471748215213553},
    };
    bool pass = true;
    for (const auto& pin : cases) {
        cpu::scf::KUHF method{
            cpu::scf::BasisSet::STO3G, pin.mesh, pin.alpha, pin.beta, 0, 1e-12};
        for (bool write : {false, true}) {
            frame.meta.get(kEnergy) = 11;
            frame.meta.get(kEnergyElectronic) = 12;
            if (write)
                method.run(frame);
            else
                method.run(std::as_const(frame));
            const double ev = method.energy() * units::kHartreeInEv;
            std::printf(
                "mesh=%dx%dx%d alpha=%d write=%d converged=%d iterations=%d "
                "total=%.16f frame=%.16f electronic_frame=%.16f\n",
                pin.mesh[0], pin.mesh[1], pin.mesh[2], pin.alpha, write,
                method.converged(), method.iterations(), method.energy(),
                frame.meta.get(kEnergy), frame.meta.get(kEnergyElectronic));
            pass &=
                method.converged()
                && std::abs(method.energy() - pin.total) <= 1e-6
                && std::abs(frame.meta.get(kEnergy) - (write ? ev : 11)) <= 1e-8
                && std::abs(frame.meta.get(kEnergyElectronic)
                            - (write ? ev : 12))
                       <= 1e-8;
        }
    }
    return pass ? 0 : 1;
}
