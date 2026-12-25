/// Public CPU client. Arguments: molecule, dt, steps, z kick, frozen (0/1), stride.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rt_td.h"
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    using namespace ATV;
    if (argc != 7)
        return 2;
    const std::string molecule = argv[1];
    const bool water = molecule == "water-sto3g";
    if (!water && molecule != "h2-1.4-bohr" && molecule != "h2-1.8-bohr")
        return 2;
    const double half = molecule == "h2-1.4-bohr" ? .7 : .9;
    cpu::Frame frame(water ? 3 : 2);
    for (int i = 0; i < (water ? 3 : 2); ++i) {
        frame.span(kAtom_atomic_number)[i] = water && i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = 0;
        frame.span(kAtom_y)[i] =
            (water && i ? (i == 1 ? 1.43 : -1.43) : 0) * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = (water ? (i ? -1.1 : 0) : (i ? half : -half))
                                 * units::kBohrInAngstrom;
    }
    frame.box = cpu::Box::cubic(40.);
    cpu::scf::RHF hf(cpu::scf::BasisSet::STO3G, 0, 1e-12, 200);
    cpu::scf::RTTDHF rt(hf, std::stod(argv[2]), std::stoll(argv[3]),
                        {0, 0, std::stod(argv[4])}, std::stoi(argv[5]),
                        std::stoll(argv[6]));
    const auto trace = rt.run(frame);
    std::cout << std::setprecision(17);
    for (const auto& s : trace.samples) {
        std::cout << "RT " << s.time;
        for (double d : s.dipole)
            std::cout << " " << d;
        std::cout << " " << s.electrons << " " << s.hermiticity << " "
                  << s.idempotency;
        for (auto z : s.density)
            std::cout << " " << z.real() << " " << z.imag();
        std::cout << "\n";
    }
}
