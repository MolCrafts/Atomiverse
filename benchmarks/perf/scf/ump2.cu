/// @file benchmarks/perf/scf/ump2.cu
/// @brief Paired public CPU and CUDA UMP2 calls on a water-chain cation.
/// UHF selects a common root before timing. Each sample runs CPU then CUDA.
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/cuda/scf/mp2.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#include "water_chain.h"

#include <chrono>
#include <optional>

namespace {
using namespace ATV;
using namespace atv_perf;
namespace wc = atv_perf::water_chain;

ATV_PERF_CASE(s, {"scf.ump2",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "paired CPU and CUDA UMP2, STO-3G water-chain cation",
                  {"cold", "warm"},
                  0.03,
                  1e-4}) {
    const int waters = s.size(4);
    if (waters < 1 || waters > 32
        || wc::planned_bytes(7 * waters) > 4.0 * (1ULL << 30))
        throw UsageError("water chain outside 4 GiB dense workspace budget");
    const int alpha = 5 * waters, beta = alpha - 1;
    constexpr auto basis = cpu::scf::BasisSet::STO3G;
    auto frame = wc::make(waters);
    // Align the chain with the molecular dipoles to distinguish its ends.
    for (int i = 0; i < 3 * waters; ++i) {
        frame.span(kAtom_z)[i] += frame.span(kAtom_x)[i];
        frame.span(kAtom_x)[i] = 0;
    }
    // Prepare the common open-shell density outside the timed pair.
    // Both solvers still canonicalize their own orbitals before MP2.
    cpu::scf::UHF seed(basis, alpha, beta, 1, 1e-12, wc::kMaxIterations);
    seed.conv_tol_grad = 1e-12;
    seed.run(frame);
    if (!seed.converged())
        throw std::runtime_error("UHF seed did not converge");
    using Spin = cpu::scf::SlaterDeterminant::Spin;
    const cpu::scf::SCFInitialGuess guess{
        seed.determinant().density(Spin::alpha),
        seed.determinant().density(Spin::beta), true, true};
    auto gpu_frame = frame;
    const bool cold = wc::cold(s.variant());
    std::optional<cpu::scf::UHF> host;
    std::optional<cuda::scf::UHF> device;
    std::optional<cpu::scf::MP2<cpu::scf::UHF>> cpu_mp2;
    std::optional<cuda::scf::MP2> gpu_mp2;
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
        cpu_seconds += std::chrono::duration<double>(middle - start).count();
        cuda_seconds += std::chrono::duration<double>(end - middle).count();
        wc::require(ref);
        wc::require(result);
        if (!device->last_scf_on_device())
            throw std::runtime_error("expected device UHF");
    };
    s.warmup(pair);
    cpu_seconds = cuda_seconds = 0;
    s.measure(1, "pair", pair);
    s.metric("cpu_mean", cpu_seconds / s.repeats(), "s");
    s.metric("cuda_mean", cuda_seconds / s.repeats(), "s");
    s.metric("atoms", 3 * waters, "count");
    s.metric("nao", 7 * waters, "count");
    s.metric("alpha", alpha, "count");
    s.metric("beta", beta, "count");
    constexpr auto why = "CPU UMP2 on the same UHF seed, SCF tolerance 1e-12, "
                         "CPU gradient 1e-10";
    s.check_cpu_twin("e_tot", result.e_tot, ref.e_tot, 0, 1e-9, "Ha", why);
    s.check_cpu_twin("e_corr", result.e_corr, ref.e_corr, 0, 1e-9, "Ha", why);
    s.check_cpu_twin("e_os", result.e_corr_os, ref.e_corr_os, 0, 1e-9, "Ha",
                     why);
    s.check_cpu_twin("e_ss", result.e_corr_ss, ref.e_corr_ss, 0, 1e-9, "Ha",
                     why);
}
} // namespace
