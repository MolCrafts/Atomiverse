/// @file benchmarks/perf/scf/ump2.cu
/// @brief Paired public CPU and CUDA UMP2 calls on a water-chain cation.
/// UHF selects a common root before timing. Each sample runs CPU then CUDA.
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/cuda/scf/mp2.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#include "ump2_chain.h"

#include <chrono>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace ATV;
using namespace atv_perf;
namespace wc = atv_perf::water_chain;

ATV_PERF_CASE(s, {"scf.ump2",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "paired CPU and CUDA UMP2, STO-3G water-chain cation",
                  {"cold", "warm", "seeded"},
                  0.03,
                  1e-4}) {
    auto [frame, guess] = wc::cation(s);
    const int waters = s.size(4);
    const int alpha = 5 * waters, beta = alpha - 1;
    constexpr auto basis = cpu::scf::BasisSet::STO3G;
    auto gpu_frame = frame;
    const bool cold = wc::cold(s.variant());
    std::optional<cpu::scf::UHF> host;
    std::optional<cuda::scf::UHF> device;
    std::optional<cpu::scf::MP2<cpu::scf::UHF>> cpu_mp2;
    std::optional<cuda::scf::MP2> gpu_mp2;
    std::vector<std::pair<double, double>> samples;
    samples.reserve(s.repeats());
    double cpu_seconds = 0, cuda_seconds = 0;
    wc::Result ref{}, result{};
    const auto pair = [&] {
        if (cold || !host) {
            cpu_mp2.emplace(
                host.emplace(basis, alpha, beta, 1, 1e-12, wc::kMaxIterations));
            // Energy convergence alone leaves DIIS orbital errors in the MP2 gaps.
            host->conv_tol_grad = 1e-10;
            gpu_mp2.emplace(device.emplace(basis, alpha, beta, 1, 1e-12,
                                           wc::kMaxIterations));
        }
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        ref = cpu_mp2->run(frame, &guess);
        const auto middle = Clock::now();
        result = gpu_mp2->run(gpu_frame, &guess);
        const auto end = Clock::now();
        const double cpu =
            std::chrono::duration<double>(middle - start).count();
        const double gpu = std::chrono::duration<double>(end - middle).count();
        samples.emplace_back(cpu, gpu);
        cpu_seconds += cpu;
        cuda_seconds += gpu;
        wc::require(ref);
        wc::require(result);
        if (!device->last_scf_on_device())
            throw std::runtime_error("expected device UHF");
    };
    s.warmup(pair);
    samples.clear();
    cpu_seconds = cuda_seconds = 0;
    s.measure(1, "pair", pair);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        s.metric("cpu_sample_" + std::to_string(i), samples[i].first, "s");
        s.metric("cuda_sample_" + std::to_string(i), samples[i].second, "s");
    }
    s.metric("cpu_mean", cpu_seconds / s.repeats(), "s");
    s.metric("cuda_mean", cuda_seconds / s.repeats(), "s");
    s.metric("atoms", 3 * waters, "count");
    s.metric("nao", 7 * waters, "count");
    s.metric("alpha", alpha, "count");
    s.metric("beta", beta, "count");
    constexpr auto why = "CPU UMP2 on the same UHF seed, SCF tolerance 1e-12, "
                         "CPU gradient 1e-10";
    s.metric("cpu_iterations", host->iterations(), "count");
    s.metric("cuda_iterations", device->iterations(), "count");
    s.metric("cpu_converged", host->converged(), "bool");
    s.metric("cuda_converged", device->converged(), "bool");
    s.check_cpu_twin("e_uhf", device->energy(), host->energy(), 0, 1e-9, "Ha",
                     why);
    s.check_cpu_twin("e_tot", result.e_tot, ref.e_tot, 0, 1e-9, "Ha", why);
    s.check_cpu_twin("e_corr", result.e_corr, ref.e_corr, 0, 1e-9, "Ha", why);
    s.check_cpu_twin("e_os", result.e_corr_os, ref.e_corr_os, 0, 1e-9, "Ha",
                     why);
    s.check_cpu_twin("e_ss", result.e_corr_ss, ref.e_corr_ss, 0, 1e-9, "Ha",
                     why);
}
} // namespace
