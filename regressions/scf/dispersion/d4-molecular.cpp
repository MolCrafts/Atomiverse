// Isolated PBE-D4 public consumer. Read one archived XYZ from stdin.
// Pass cuda for device evaluation. The default uses the CPU.
// Print s9, energy [Ha] and atom-major forces [Ha/Bohr] for each setting.
#include "atomiverse/cpu/scf/dftd4.h"
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/scf/dftd4.cuh"
#endif
#include <iomanip>
#include <iostream>
#include <map>
#include <string>

int main(int argc, char** argv) {
    using namespace ATV;
    const std::map<std::string, int> elements{{"H", 1}, {"C", 6},   {"N", 7},
                                              {"O", 8}, {"Cl", 17}, {"Br", 35}};
    int n;
    std::string comment;
    if (!(std::cin >> n >> comment) || n < 1 || !comment.starts_with("charge="))
        return 1;
    cpu::Frame frame(n);
    for (int i = 0; i < n; ++i) {
        std::string symbol;
        double x, y, z;
        if (!(std::cin >> symbol >> x >> y >> z))
            return 1;
        frame.span(kAtom_atomic_number)[i] = elements.at(symbol);
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = z;
    }
    frame.box = cpu::Box::cubic(20);
    auto replay = [&](auto& d4) {
        d4.charge = std::stod(comment.substr(7));
        for (int s9 : {0, 1}) {
            d4.s9 = s9;
            std::cout << std::setprecision(17) << s9 << ' ' << d4.energy(frame);
            for (const auto& force : d4.forces(frame))
                for (double component : force)
                    std::cout << ' ' << component;
            std::cout << '\n';
        }
    };
    if (argc == 1) {
        cpu::scf::D4 d4;
        replay(d4);
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
    } else if (argc == 2 && std::string(argv[1]) == "cuda") {
        ATV::cuda::scf::D4 d4;
        replay(d4);
#endif
    } else {
        return 1;
    }
}
