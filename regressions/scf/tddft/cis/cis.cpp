#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/methods.h"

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
            frame.span(kAtom_x)[i] = r[0];
            frame.span(kAtom_y)[i] = r[1];
            frame.span(kAtom_z)[i] = r[2];
        }
        RHF rhf{methane ? BasisSet::STO3G : BasisSet::Pople631Gs, 0, 1e-12,
                200};
        rhf.run(frame);
        if (!rhf.converged())
            throw std::runtime_error("RHF failed");
        const int k = methane ? 20 : 5;
        for (auto ch :
             {ExcitationChannel::singlet, ExcitationChannel::triplet}) {
            const auto result = TDA<RHF>{rhf}.run(k, ch);
            const auto& mu = result.transition_dipole_au;
            if (!result.tda || result.alda || result.channel != ch
                || result.energy_ev.size() != k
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
