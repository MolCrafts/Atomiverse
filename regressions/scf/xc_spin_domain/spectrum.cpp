/// Fixed-occupation H2 compatibility probe, outside CTest.
#include "../../gpw/pbe-family/h3_fixture.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/gpw/gpw_solver.cuh"
#endif
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace ATV;
namespace fixture = pbe_periodic_uks_fixture;

template <class Method>
std::array<double, 9> measure(const char* backend, int trial, bool recovered) {
    auto frame = fixture::h3();
    frame.set_nlocal(2);
    auto kinds = fixture::kinds();
    if (recovered) {
        // Unshifted empty-beta geometry from 51f6c53ad, in bohr.
        constexpr double a = units::kBohrInAngstrom;
        frame.span(kAtom_x)[0] = 5.45 * a;
        frame.span(kAtom_y)[0] = 5.15 * a;
        frame.span(kAtom_z)[0] = 4.4 * a;
        frame.span(kAtom_x)[1] = 6.55 * a;
        frame.span(kAtom_y)[1] = 5.65 * a;
        frame.span(kAtom_z)[1] = 4.8 * a;
        kinds[0].pot = cpu::gpw::GthPotential(molrs::Element::H, "GTH-PADE-q1");
    }
    Method method{kinds, fixture::cutoff_ry, cpu::xc::XCType::PBE};
    fixture::configure(method, 0);
    method.eps_default = 1e-14;
    if (recovered) {
        method.max_iter = 200;
        method.residual_tol = 1e-9;
    } else {
        method.residual_tol = 1e-10;
    }
    method.build(frame);
    const auto start = std::chrono::steady_clock::now();
    const auto& r = method.run(frame);
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - start;
    if (!r.converged || r.eps.size() != 4 || r.eps_beta.size() != 4)
        throw std::runtime_error("missing converged H2 spin spectrum");
    std::printf("{\"backend\":\"%s\",\"case\":\"%s\",\"trial\":%d,\"seconds\":%"
                ".9g,\"energy\":%"
                ".17g,\"alpha\":[",
                backend, recovered ? "recovered" : "tight", trial,
                elapsed.count(), r.e_total);
    for (int i = 0; i < 4; ++i)
        std::printf("%s%.17g", i ? "," : "", r.eps[i]);
    std::printf("],\"beta\":[");
    for (int i = 0; i < 4; ++i)
        std::printf("%s%.17g", i ? "," : "", r.eps_beta[i]);
    std::puts("]}");
    std::fflush(stdout);
    return {r.e_total,     r.eps[0],      r.eps[1],      r.eps[2],     r.eps[3],
            r.eps_beta[0], r.eps_beta[1], r.eps_beta[2], r.eps_beta[3]};
}

int main() {
    // CP2K 2026.2 total energy. Virtual levels are CPU compatibility checks.
    bool passed = true;
    for (bool recovered : {false, true}) {
        const double energy =
            recovered ? -0.743392807980128 : -0.857086624204301;
        for (int trial = 0; trial <= 2; ++trial) {
            const auto host =
                measure<cpu::gpw::GpwDft>("cpu", trial, recovered);
            passed &= std::abs(host[0] - energy) <= 5e-6;
#ifdef ATV_HAS_CUDA
            const auto device =
                measure<cuda::gpw::GpwDft>("cuda", trial, recovered);
            passed &= std::abs(device[0] - energy) <= 5e-6;
            for (std::size_t i = 0; i < host.size(); ++i)
                passed &= std::isfinite(host[i])
                          && std::abs(device[i] - host[i])
                                 <= 1e-9 * std::abs(host[i]);
#endif
        }
    }
    return passed ? 0 : 1;
}
