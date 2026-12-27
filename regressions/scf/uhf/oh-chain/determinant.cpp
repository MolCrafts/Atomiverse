/// @brief Emit UHF orbitals, occupations and density for offline PySCF checks.
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/cpu/units/frame.h"

#include <iomanip>
#include <iostream>

int main() {
    using namespace ATV;
    using namespace cpu::scf;
    using Spin = SlaterDeterminant::Spin;
    std::cout << std::setprecision(17);
    for (int n : {5, 16}) {
        cpu::Frame frame(2 * n);
        units::annotate(frame, "electronic");
        frame.box = cpu::Box::cubic(40);
        for (int i = 0; i < 2 * n; ++i) {
            frame.span(kAtom_atomic_number)[i] = i % 2 ? 1 : 8;
            frame.span(kAtom_x)[i] = (i / 2) * (n == 5 ? 1.5 : 3.5);
            frame.span(kAtom_y)[i] = 0;
            frame.span(kAtom_z)[i] = i % 2 ? 0.96966 : 0;
        }
        UHF method{BasisSet::Def2SVP, 5 * n, 4 * n, 0, 1e-12,
                   n == 5 ? 200 : 400};
        method.init_guess = InitGuess::MINAO;
        method.conv_tol_grad = 1e-10;
        method.damping_factor = 0;
        method.diis_start_iter = 1;
        method.diis_max_vectors = n == 5 ? 6 : 8;
        method.run(frame);
        if (!method.converged())
            return 1;
        const auto& det = method.determinant();
        std::cout << "oh" << n << ' ' << method.energy();
        for (auto spin : {Spin::alpha, Spin::beta}) {
            for (double f : det.occupations(spin))
                std::cout << ' ' << f;
            const auto density = det.density(spin);
            for (const auto* matrix : {&det.coefficients(spin), &density})
                for (size_t i = 0; i < matrix->shape()[0]; ++i)
                    for (size_t j = 0; j < matrix->shape()[1]; ++j)
                        std::cout << ' ' << (*matrix)(i, j);
        }
        std::cout << '\n';
    }
}
