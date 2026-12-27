/// @brief Standalone public RHF response against the two water pins in REFERENCE.md.
#include <cmath>
#include <cstdio>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/units/frame.h"

int main() {
    using namespace ATV;

    cpu::Frame frame(3);
    units::annotate(frame, "electronic");
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_x)[0] = 0.0;
    frame.span(kAtom_y)[0] = 0.0;
    frame.span(kAtom_z)[0] = 0.1173;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = 0.0;
    frame.span(kAtom_y)[1] = 0.7572;
    frame.span(kAtom_z)[1] = -0.4692;
    frame.span(kAtom_atomic_number)[2] = 1;
    frame.span(kAtom_x)[2] = 0.0;
    frame.span(kAtom_y)[2] = -0.7572;
    frame.span(kAtom_z)[2] = -0.4692;
    frame.box = cpu::Box::cubic(20.0);

    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    rhf.tol = 1e-12;
    rhf.max_iter = 200;
    rhf.run(frame);

    const auto alpha = cpu::scf::Polarizability<cpu::scf::RHF>{rhf}.run();

    // PySCF 2.14.0 analytic CPHF (and FD dμ/dF) — REFERENCE.md.
    const double want[3] = {0.04190863, 5.20973255, 2.12715820};
    const double tol = 1e-5;
    bool ok = true;
    for (int a = 0; a < 3; ++a) {
        const double got = alpha(a, a);
        const double diff = std::fabs(got - want[a]);
        std::printf("alpha[%d%d] got=%.10f want=%.10f |diff|=%.3e\n", a, a, got,
                    want[a], diff);
        ok = ok && diff < tol;
    }
    // PySCF 2.15.1 Richardson derivatives in input order (field, component).
    constexpr double directions[][3] = {
        {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 2, 3}, {-2, 1, 1}};
    constexpr double response[][3] = {
        {0.041908686533, -3.78401e-11, -1.388824e-8},
        {-2.34563e-13, 5.209732547365, 2.577198e-9},
        {-1.29087e-13, 7.901087e-11, 2.127158175955},
        {0.011200558654, 2.784719233765, 1.705520815897},
        {-0.034218278754, 2.126864480665, 0.868408704737}};
    for (int k = 0; k < 5; ++k) {
        const auto& d = directions[k];
        const double norm = std::hypot(d[0], d[1], d[2]);
        for (int a = 0; a < 3; ++a) {
            double projected = 0;
            for (int b = 0; b < 3; ++b)
                projected += alpha(a, b) * d[b] / norm;
            std::printf("direction %d component %d got=%.10f want=%.10f\n", k,
                        a, projected, response[k][a]);
            ok = ok && std::abs(projected - response[k][a]) < tol;
        }
    }
    const double iso = (alpha(0, 0) + alpha(1, 1) + alpha(2, 2)) / 3.0;
    std::printf("alpha_iso = %.8f a.u. (STO-3G, unphysical vs exp ~9–10)\n",
                iso);
    if (!ok) {
        std::printf("FAIL: polarizability off PySCF oracle (tol %.0e a.u.)\n",
                    tol);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
