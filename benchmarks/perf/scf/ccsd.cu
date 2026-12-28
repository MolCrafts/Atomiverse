/// @file benchmarks/perf/scf/ccsd.cu
/// @brief Time the complete public RHF + CCSD call on a water chain.
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cuda/scf/ccsd.cuh"
#include "water_chain.h"

#include <chrono>

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"cuda-ccsd.energy",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "RHF + restricted CCSD, STO-3G water chain",
                  {"diis"},
                  0.03,
                  1e-4}) {
    const int waters = s.size(4);
    if (waters < 1 || waters > 215 / 7)
        throw UsageError("--size must be in [1, 30]");
    const auto frame = water_chain::make(waters);
    constexpr auto basis = cpu::scf::BasisSet::STO3G;
    cuda::scf::RHF hf{basis, 0, 1e-12, water_chain::kMaxIterations};
    cuda::scf::CCSD cc{hf};
    s.warmup([&] { cc.calc_energy(frame); });
    cpu::scf::CCSDResult result;
    s.measure(1, "call", [&] { result = cc.calc_energy(frame); });
    s.metric("nao", 7 * waters, "count");
    s.metric("iterations", result.iterations, "count");
    s.metric("e_corr", result.e_corr, "Ha");
    s.metric("e_tot", result.e_tot, "Ha");
    if (s.param_number("twin", 1)) {
        cpu::scf::RHF reference{basis, 0, 1e-12, water_chain::kMaxIterations};
        reference.conv_tol_grad = 1e-11;
        cpu::scf::CCSD<cpu::scf::RHF> twin{reference};
        const auto start = std::chrono::steady_clock::now();
        const auto ref = twin.calc_energy(frame);
        const std::chrono::duration<double> elapsed =
            std::chrono::steady_clock::now() - start;
        s.metric("cpu_seconds", elapsed.count(), "s");
        s.check_cpu_twin("e_corr", result.e_corr, ref.e_corr, 0, 1e-9, "Ha",
                         "CPU RHF + CCSD");
        s.check_cpu_twin("e_tot", result.e_tot, ref.e_tot, 0, 1e-9, "Ha",
                         "CPU RHF + CCSD");
    }
}
} // namespace
