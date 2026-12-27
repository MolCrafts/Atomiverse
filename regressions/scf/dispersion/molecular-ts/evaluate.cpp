#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#ifdef TS_CUDA
#include "atomiverse/cuda/scf/tkatchenko_scheffler.cuh"
namespace method = ATV::cuda::scf;
#else
namespace method = ATV::cpu::scf;
#endif
#include <iomanip>
#include <iostream>

// Read one of the oracle XYZ decks (Bohr), print correction and differences.
int main() {
    using namespace ATV;
    log_init({.console = false});
    int n;
    if (!(std::cin >> n) || n < 1)
        return 2;
    std::string line;
    std::getline(std::cin, line);
    std::getline(std::cin, line);
    cpu::Frame frame(n);
    for (int a = 0; a < n; ++a) {
        std::string symbol;
        std::cin >> symbol;
        int z = symbol == "H" ? 1 : symbol == "C" ? 6 : symbol == "O" ? 8 : 0;
        if (!z)
            return 2;
        frame.span(kAtom_atomic_number)[a] = z;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            double x;
            if (!(std::cin >> x))
                return 2;
            frame.span(key)[a] =
                units::convert(x, units::Length::Bohr, units::Length::Angstrom);
        }
    }
    method::RHF hf(cpu::scf::BasisSet::STO3G, 0, 1e-13, 200);
#ifndef TS_CUDA
    // Energy convergence alone does not resolve the density to FP64 force precision.
    hf.conv_tol_grad = 1e-12;
#endif
    auto bare = hf.forces(frame);
#ifndef TS_CUDA
    hf.reset_history();
#endif
    method::TkatchenkoScheffler ts(hf, 0.94, 20);
    auto total = ts.run(frame);
    if (frame.meta.get(kEnergy) != total.energy
        || frame.meta.get(kEnergyElectronic) != total.energy)
        return 3;
    int axis = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
        for (int i = 0; i < n; ++i)
            if (frame.span(key)[i] != total.forces(i, axis))
                return 4;
#ifdef TS_CUDA
        // The corrected total must use the very same bare reference.
        for (int i = 0; i < n; ++i)
            if (total.forces(i, axis)
                != bare.forces(i, axis) + ts.correction.forces(i, axis))
                return 5;
#endif
        ++axis;
    }
    std::cout << std::setprecision(17)
              << ts.correction.energy * units::kEvInHartree << " "
              << (total.energy - bare.energy) * units::kEvInHartree << "\n";
    for (int i = 0; i < n; ++i) {
        const auto& a = ts.atoms[i];
        std::cout << a.volume << " " << a.alpha << " " << a.c6 << " "
                  << a.radius << " " << a.adjoint;
        for (int k = 0; k < 3; ++k)
            std::cout << " " << ts.fixed_forces(i, k);
        for (int k = 0; k < 3; ++k)
            std::cout << " "
                      << ts.correction.forces(i, k)
                             * units::kEvPerAngstromInHartreePerBohr;
        for (int k = 0; k < 3; ++k)
            std::cout << " "
                      << (total.forces(i, k) - bare.forces(i, k))
                             * units::kEvPerAngstromInHartreePerBohr;
        std::cout << "\n";
    }
}
