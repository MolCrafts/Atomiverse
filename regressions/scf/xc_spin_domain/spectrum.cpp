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
std::array<double, 9> measure(const char* backend, int trial) {
    auto frame = fixture::h3();
    frame.set_nlocal(2);
    Method method{fixture::kinds(), fixture::cutoff_ry, cpu::xc::XCType::PBE};
    fixture::configure(method, 0);
    method.residual_tol = 1e-10;
    method.eps_default = 1e-14;
    method.build(frame);
    const auto start = std::chrono::steady_clock::now();
    const auto& r = method.run(frame);
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - start;
    if (!r.converged || r.eps.size() != 4 || r.eps_beta.size() != 4)
        throw std::runtime_error("missing converged H2 spin spectrum");
    std::printf("{\"backend\":\"%s\",\"trial\":%d,\"seconds\":%.9g,\"energy\":%"
                ".17g,\"alpha\":[",
                backend, trial, elapsed.count(), r.e_total);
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
    constexpr double energy = -0.857086624204301;
    bool passed = true;
    for (int trial = 0; trial <= 2; ++trial) {
        const auto host = measure<cpu::gpw::GpwDft>("cpu", trial);
        passed &= std::abs(host[0] - energy) <= 5e-6;
#ifdef ATV_HAS_CUDA
        const auto device = measure<cuda::gpw::GpwDft>("cuda", trial);
        passed &= std::abs(device[0] - energy) <= 5e-6;
        for (std::size_t i = 0; i < host.size(); ++i)
            passed &=
                std::isfinite(host[i])
                && std::abs(device[i] - host[i]) <= 1e-9 * std::abs(host[i]);
#endif
    }
    return passed ? 0 : 1;
}
