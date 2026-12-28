/// Standalone replay. Read Z x y z (angstrom) from the o2_water4 deck.
/// Write the common occupied columns in spherical AO order.
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/methods.h"
#include <cstdio>

int main(int argc, char** argv) {
    using namespace ATV;
    using namespace ATV::cpu::scf;
    if (argc != 2)
        return 1;
    cpu::Frame frame(14);
    frame.box = cpu::Box::cubic(40.);
    for (int i = 0; i < 14; ++i) {
        int z;
        double x, y, r;
        if (std::scanf("%d%lf%lf%lf", &z, &x, &y, &r) != 4)
            return 1;
        frame.span(kAtom_atomic_number)[i] = z;
        frame.span(kAtom_mass)[i] = z == 8 ? 15.999 : 1.008;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = r;
    }
    ROHF method(BasisSet::Def2SVP, 29, 27);
    method.tol = 1e-12;
    method.conv_tol_grad = 1e-8;
    method.max_iter = 200;
    method.diis_max_vectors = 12;
    method.init_guess = InitGuess::MINAO;
    method.damping_factor = 0.0;
    method.diis_start_iter = 1;
    method.run(frame);
    if (!method.converged())
        return 1;
    using Spin = SlaterDeterminant::Spin;
    const auto& det = method.determinant();
    if (det.n_electrons(Spin::alpha) != 29 || det.n_electrons(Spin::beta) != 27)
        return 1;
    const auto& c = det.coefficients(Spin::alpha);
    auto* out = std::fopen(argv[1], "w");
    if (!out)
        return 1;
    for (size_t i = 0; i < c.shape()[0]; ++i) {
        for (int j = 0; j < 29; ++j)
            std::fprintf(out, "%.17g%c", c(i, j), j == 28 ? '\n' : ' ');
    }
    return std::fclose(out);
}
