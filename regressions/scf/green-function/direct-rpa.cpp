/// @file regressions/scf/green-function/direct-rpa.cpp
/// @brief Standalone public direct RPA replay against PySCF 2.15.1 (REFERENCE.md).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rpa.h"

#ifdef RPA_CUDA
#include "atomiverse/cuda/scf/rpa.cuh"
#endif
namespace {
using namespace ATV;
using namespace ATV::cpu::scf;

void check(const char* label, double value, double pin, double tol = 1e-6) {
    std::printf("%s %.16g (pin %.16g)\n", label, value, pin);
    if (!(std::abs(value - pin) <= tol))
        throw std::runtime_error(label);
}

template <class Method, class Response>
DirectRPAResult solve(Method& hf, const Response& rpa, cpu::Frame& frame,
                      double reference, const DirectRPAResult& pin) {
    DirectRPAResult last;
    auto require_missing = [&] {
        try {
            rpa.run();
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("accepted missing or stale RHF result");
    };
    require_missing();
    hf.run(frame);
    if (!hf.converged())
        throw std::runtime_error("RHF did not converge");
    for (int repeat = 0; repeat < 2; ++repeat) {
        last = rpa.run();
        const auto& result = last;
        const auto& roots = result.omega_ha;
        check("RHF", hf.energy(), reference);
        check("Ec", result.e_corr, pin.e_corr);
        check("Etot", result.e_tot, pin.e_tot);
        check("Tr A", result.tr_A, pin.tr_A);
        if (roots.size() != pin.omega_ha.size() || roots.front() <= 0
            || !std::is_sorted(roots.begin(), roots.end()))
            throw std::runtime_error("invalid spectrum");
        for (std::size_t i = 0; i < roots.size(); ++i)
            check("Omega", roots[i], pin.omega_ha[i]);
        const double sum = std::accumulate(roots.begin(), roots.end(), 0.);
        check("plasmon", result.e_corr, (sum - result.tr_A) / 2, 1e-12);
        check("total", result.e_tot, hf.energy() + result.e_corr, 1e-12);
        if (roots.size() == 1 && result.e_corr >= -0.013)
            throw std::runtime_error("insufficient H2 correlation");
    }
    cpu::Frame invalid(1);
    invalid.span(kAtom_atomic_number)[0] = 1; // odd electron count
    invalid.box = frame.box;
    try {
        hf.run(invalid);
    } catch (const std::exception&) {
        require_missing();
        return last;
    }
    throw std::runtime_error("RHF accepted isolated neutral H");
}

void replay(cpu::Frame& frame, double reference, const DirectRPAResult& pin) {
    RHF hf{BasisSet::STO3G, 0, 1e-12, 100};
    hf.conv_tol_grad = 1e-13;
    const auto cpu_result =
        solve(hf, DirectRPA<RHF>{hf}, frame, reference, pin);
#ifdef RPA_CUDA
    namespace gpu = ATV::cuda::scf;
    gpu::RHF device{BasisSet::STO3G, 0, 1e-12, 100, 0., false};
    const auto result =
        solve(device, gpu::DirectRPA<gpu::RHF>{device}, frame, reference, pin);
    auto parity = [](const char* label, double value, double cpu_value) {
        check(label, value, cpu_value, 1e-9 * std::abs(cpu_value));
    };
    parity("RHF parity", result.e_tot - result.e_corr,
           cpu_result.e_tot - cpu_result.e_corr);
    parity("Ec parity", result.e_corr, cpu_result.e_corr);
    parity("Etot parity", result.e_tot, cpu_result.e_tot);
    parity("trace parity", result.tr_A, cpu_result.tr_A);
    for (size_t i = 0; i < result.omega_ha.size(); ++i)
        parity("root parity", result.omega_ha[i], cpu_result.omega_ha[i]);
#endif
}
} // namespace

int main() {
    cpu::Frame h2(2), water(3);
    for (auto* frame : {&h2, &water}) {
        frame->box = cpu::Box::cubic(20.);
        for (int i = 0; i < frame->nlocal(); ++i) {
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                frame->span(key)[i] = 0.;
            frame->span(kAtom_atomic_number)[i] = 1;
        }
    }
    h2.span(kAtom_z)[1] = 0.74;
    water.span(kAtom_atomic_number)[0] = 8;
    water.span(kAtom_y)[1] = 0.7572;
    water.span(kAtom_y)[2] = -0.7572;
    water.span(kAtom_z)[0] = 0.1173;
    water.span(kAtom_z)[1] = water.span(kAtom_z)[2] = -0.4692;
    replay(h2, -1.1167593073964255,
           {-0.02063307374892477,
            -1.1373923811453504,
            {1.5708521282783123},
            1.6121182757761747});
    replay(water, -74.96302313846286,
           {-0.05232304225749882,
            -75.01534618072036,
            {1.070810651266245, 1.136906216347578, 1.1805315744990097,
             1.2504626151728777, 1.419211429140376, 1.6106752160548765,
             2.114956630597913, 2.134717379513242, 20.90956259172864,
             21.026213964928612},
            53.95869435376642});
}
