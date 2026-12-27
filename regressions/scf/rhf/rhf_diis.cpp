// Emit RHF occupations and occupied coefficients for check_diis.py.
#include <iomanip>
#include <iostream>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/rhf.h"

int main() {
    using namespace ATV;
    using namespace ATV::cpu::scf;
    cpu::Frame frame(3);
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = 0.;
        frame.span(kAtom_y)[i] = i == 0 ? 0. : (i == 1 ? .7572 : -.7572);
        frame.span(kAtom_z)[i] = i == 0 ? .1173 : -.4692;
    }
    frame.box = cpu::Box::cubic(40.);
    std::cout << std::setprecision(17);
    for (int space : {2, 8}) {
        for (int start : {1, 4}) {
            RHF rhf{BasisSet::Def2SVP, 0, 1e-12, 200};
            rhf.init_guess = InitGuess::Hcore;
            rhf.conv_tol_grad = 1e-8;
            rhf.damping_factor = 0.;
            rhf.diis_max_vectors = space;
            rhf.diis_start_iter = start;
            rhf.run(frame);
            if (!rhf.converged())
                return 1;
            const auto& det = rhf.determinant();
            constexpr auto spin = SlaterDeterminant::Spin::alpha;
            const auto& occ = det.occupations(spin);
            const auto& c = det.coefficients(spin);
            std::cout << "RHF " << space << ' ' << start << ' ' << rhf.energy();
            for (double f : occ)
                std::cout << ' ' << 2 * f;
            for (std::size_t i = 0; i < c.shape(0); ++i)
                for (std::size_t j = 0; j < occ.size(); ++j)
                    if (occ(j) > 0)
                        std::cout << ' ' << c(i, j);
            std::cout << '\n';
        }
    }
}
