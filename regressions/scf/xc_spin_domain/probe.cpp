// Offline public point replay. The second tuple isolates exchange for diagnosis.
#include "atomiverse/cpu/planewave/internal/xc_builder.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/internal/pbe_libxc722.h"
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>

int main(int argc, char** argv) {
    using namespace ATV;
    using namespace cpu::xc;
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "native"))
        return 2;
    const auto endpoint = argc == 2 ? electronic::PbeEndpoint::Native
                                    : electronic::PbeEndpoint::Libxc722Analytic;
    std::cout << "policy " << (argc == 2 ? "native" : "analytic") << '\n';
    std::string label;
    double a, b, aa, ab, bb;
    std::cout << std::setprecision(17);
    while (std::cin >> label) {
        if (!(std::cin >> a >> b >> aa >> ab >> bb))
            return 1;
        auto p = evaluate_xc(XCType::PBE, a, b, aa, ab, bb, false, endpoint);
        double ea = 0, eb = 0, va = 0, vb = 0, sa = 0, sb = 0;
        if (endpoint == electronic::PbeEndpoint::Libxc722Analytic) {
            electronic::internal::PbeSpinValue x;
            electronic::internal::pbe_libxc722(a, b, aa, ab, bb, &x);
            ea = (a + b) * x.epsilon;
            va = x.va;
            vb = x.vb;
            sa = x.aa;
            sb = x.bb;
        } else if (a + b >= electronic::internal::kXcVacuumDensity) {
            electronic::internal::gga_exchange_spin(
                a, std::cbrt(a), aa, ea, va, sa, electronic::kPbeParameters);
            electronic::internal::gga_exchange_spin(
                b, std::cbrt(b), bb, eb, vb, sb, electronic::kPbeParameters);
        }
        std::cout << label;
        for (double x :
             {p.energy_density, p.vrho_alpha, p.vrho_beta, p.vsigma_aa,
              p.vsigma_ab, p.vsigma_bb, ea + eb, va, vb, sa, 0., sb})
            std::cout << ' ' << x;
        std::cout << '\n';
    }
    // One period over eight padded x points, repeated three times.
    using namespace cpu::pw::internal;
    using Complex = std::complex<AccReal>;
    GVectorList modes;
    for (int h : {0, 3, -3}) {
        modes.h.push_back(h);
        modes.k.push_back(0);
        modes.l.push_back(0);
        modes.g.push_back({h * std::numbers::pi / 3, 0, 0});
    }
    PWWorkspace ws;
    ws.fft_nx = 8;
    ws.fft_ny = ws.fft_nz = 2;
    ws.nr = 32;
    ws.nc = 20;
    ws.fft = std::make_unique<FFTPlan3D>(8, 2, 2);
    ws.omega = 24;
    ws.nspin = 2;
    ws.gvec = &modes;
    ws.n_g = 3;
    ws.V_xc_G = xt::zeros<Complex>({3});
    ws.rho_spin_G.resize(2);
    ws.rho_spin_G[0] = xt::xarray<Complex>{.2, 0., 0.};
    XCBuilder builder;
    for (double b0 : {-.01, 0.}) {
        const double c = b0 == 0 ? 0 : .002;
        ws.rho_spin_G[1] = xt::xarray<Complex>{b0, c, c};
        ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
        builder.prepare(ws);
        builder.step_spin(ws, XCType::PBE, endpoint);
        std::cout << (b0 == 0 ? "kink" : "signed") << ' ' << ws.E_xc / ws.omega;
        for (const auto& spin : ws.V_xc_spin_G)
            std::cout << ' ' << spin[0].real() << ' ' << spin[1].real();
        std::cout << '\n';
    }
    // Inside the PW92 floor, only the density prefactor varies at zero
    // gradient. A negative raw step stays on this branch.
    auto raw = evaluate_xc(XCType::PBE, .2, -.01);
    auto flat = evaluate_xc(XCType::PBE, .2, 0.);
    std::cout << "raw " << raw.vrho_beta << ' '
              << (flat.energy_density - raw.energy_density) / .01 << '\n';
    return !std::cin.eof() || !std::cout;
}
