/// @brief Public single-grid PBEsol replay. Input and output in atomic units.
#include "atomiverse/cpu/gpw/gpw_solver.h"

#ifdef __CUDACC__
#include "atomiverse/cuda/gpw/gpw_solver.cuh"
#endif

#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace ATV;

template <class Method>
void check_public_method(cpu::Frame& frame, Method& method) {
    method.tol = method.eps_default = 1e-10;
    method.max_iter = 200;
    method.build(frame);
    const double energy = method.run(frame).e_total;
    auto check = [&] {
        const auto& r = method.last_result();
        if (!r.converged || !(std::abs(r.e_total - energy) < 1e-10)
            || !(std::abs(frame.meta.get(kEnergy)
                          - r.e_total * units::kHartreeInEv)
                 < 1e-10))
            throw std::runtime_error("Inconsistent GPW result or Frame energy");
    };
    check();
    method.forces(frame);
    check();
    std::ostringstream output;
    output << std::setprecision(17) << "GPW_PBESOL " << energy;
    for (int i = 0; i < frame.nlocal(); ++i)
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            output << " "
                   << frame.span(key)[i]
                          / units::kHartreePerBohrInEvPerAngstrom;
    const auto sigma = method.stress(frame);
    check();
    for (int a = 0; a < 6; ++a) {
        if (!(std::abs(frame.meta.get(kStress)[a]
                       - sigma[a] * frame.box.volume())
              < 1e-10)
            || (a >= 3 && sigma[a] != 0))
            throw std::runtime_error("Incorrect GPW virial publication");
        if (a < 3)
            output << " " << sigma[a] / units::kHartreePerBohr3InEvPerAngstrom3;
    }
    std::cout << output.str() << std::endl;
}

int main() {
    int n;
    if (!(std::cin >> n) || (n != 2 && n != 6))
        return 2;
    constexpr double ang = units::kBohrInAngstrom;
    cpu::Frame frame(n);
    frame.box = cpu::Box::orthorhombic(12 * ang, 11 * ang, 10 * ang);
    for (int i = 0; i < n; ++i) {
        int z;
        double x, y, h;
        if (!(std::cin >> z >> x >> y >> h))
            return 2;
        frame.span(kAtom_atomic_number)[i] = z;
        frame.span(kAtom_x)[i] = x * ang;
        frame.span(kAtom_y)[i] = y * ang;
        frame.span(kAtom_z)[i] = h * ang;
    }
    using namespace cpu::gpw;
    using molrs::Element;
    const auto basis = n == 2 ? "DZV-GTH-PADE" : "DZVP-MOLOPT-SR-GTH";
    std::vector<Kind> kinds{{Element::H, GaussianBasis(Element::H, basis),
                             GthPotential(Element::H, "GTH-PBE-q1")}};
    if (n == 6)
        kinds.push_back({Element::O, GaussianBasis(Element::O, basis),
                         GthPotential(Element::O, "GTH-PBE-q6")});
#ifdef __CUDACC__
    using Method = ATV::cuda::gpw::GpwDft;
#else
    using Method = GpwDft;
#endif
    Method method{kinds, 80, cpu::xc::XCType::PBEsol};
    check_public_method(frame, method);
}
