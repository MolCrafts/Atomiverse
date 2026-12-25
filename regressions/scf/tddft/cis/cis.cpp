#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/methods.h"

#ifdef CIS_CUDA
#include "atomiverse/cuda/scf/tda.cuh"
namespace backend = ATV::cuda::scf;
#else
namespace backend = ATV::cpu::scf;
#endif

int main() {
    using namespace ATV;
    using namespace cpu::scf;
    std::cout << std::setprecision(17);
    for (bool methane : {false, true}) {
        const double h = 0.629118;
        const double ch4[][3] = {
            {0, 0, 0}, {h, h, h}, {-h, -h, h}, {h, -h, -h}, {-h, h, -h}};
        const double ch2o[][3] = {{0, 0, 0},
                                  {0, 0, 1.203},
                                  {0.9345370953, 0, -0.5783091021},
                                  {-0.9345370953, 0, -0.5783091021}};
        const int n = methane ? 5 : 4;
        cpu::Frame frame(n);
        frame.box = cpu::Box::cubic(30);
        for (int i = 0; i < n; ++i) {
            const auto& r = methane ? ch4[i] : ch2o[i];
            frame.span(kAtom_atomic_number)[i] =
                i == 0 ? 6 : (!methane && i == 1 ? 8 : 1);
            // Match the geometry stored by the single-mode device Frame.
#ifdef ATV_CUDA_PRECISION_SINGLE
            using Coordinate = float;
#else
            using Coordinate = double;
#endif
            frame.span(kAtom_x)[i] = Coordinate(r[0]);
            frame.span(kAtom_y)[i] = Coordinate(r[1]);
            frame.span(kAtom_z)[i] = Coordinate(r[2]);
        }
        backend::RHF rhf{methane ? BasisSet::STO3G : BasisSet::Pople631Gs, 0,
                         1e-12, 200};
#ifdef CIS_CUDA
        rhf.with_gradient(false);
#else
        // The default sqrt(tol) residual leaves virtual gaps underconverged.
        rhf.conv_tol_grad = 1e-13;
#endif
        rhf.run(frame);
        if (!rhf.converged())
            throw std::runtime_error("RHF failed");
        const int k = methane ? 20 : 5;
        for (auto ch :
             {ExcitationChannel::singlet, ExcitationChannel::triplet}) {
            const backend::TDA<backend::RHF> solver{rhf};
            const int m = methane ? 20 : 208;
            for (int invalid : {-1, 0, m + 1}) {
                try {
                    solver.run(invalid, ch);
                } catch (const std::invalid_argument&) {
                    continue;
                }
                throw std::runtime_error("Invalid root count accepted");
            }
            const auto first = solver.run(1, ch);
            const auto full = solver.run(m, ch);
            const auto result = solver.run(k, ch);
            if (first.energy_ev.size() != 1 || full.energy_ev.size() != m
                || result.energy_ev.size() != k
                || std::abs(first.energy_ev[0] - result.energy_ev[0]) > 1e-9)
                throw std::runtime_error("Inconsistent boundary request");
            for (int i = 0; i < k; ++i)
                if (std::abs(full.energy_ev[i] - result.energy_ev[i]) > 1e-9)
                    throw std::runtime_error("Inconsistent prefix");
            const auto& mu = result.transition_dipole_au;
            if (!result.tda || result.alda || result.channel != ch
                || result.oscillator_strength.size() != k || mu.shape()[0] != k
                || mu.shape()[1] != 3)
                throw std::runtime_error("Invalid CIS result");
            for (int i = 0; i < k; ++i)
                std::cout << "CIS " << (methane ? "ch4" : "ch2o-tda") << ' '
                          << (ch == ExcitationChannel::singlet ? "singlet"
                                                               : "triplet")
                          << ' ' << rhf.energy() << ' ' << result.energy_ev[i]
                          << ' ' << result.oscillator_strength[i] << ' '
                          << mu(i, 0) << ' ' << mu(i, 1) << ' ' << mu(i, 2)
                          << '\n';
        }
    }
}
