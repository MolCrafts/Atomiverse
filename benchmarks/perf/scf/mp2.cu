/// @file benchmarks/perf/scf/mp2.cu
/// @brief scf.mp2: complete CUDA RHF + canonical MP2 calls on STO-3G
///        water chains (--size waters, default 4).
///
/// "cold": each sample is the first run of a fresh cuda::scf RHF/MP2
/// instance (constructed before the samples). "warm": one instance, called
/// again. A sample covers MP2.calc_energy through device completion: setup, SCF,
/// correlation, transfers and call cleanup; the CUDA context is initialized
/// and Frame copies are made before the samples. --param workspace_mb
/// (default 4096) is the MP2 workspace budget; the planned workspace must
/// fit it and 80% of the free device memory. Device free-memory snapshots
/// before and after the samples are metrics, not peaks. Checks: E_tot,
/// E_corr, E_os and E_ss against a CPU RHF + MP2 call on the same chain
/// (scf.mp2-cpu's settings), and against the PySCF pins (pyscf_pins.h).
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <memory>
#include <vector>

#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/mp2.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "water_chain.h"

namespace {
using namespace ATV;
using namespace atv_perf;
namespace wc = atv_perf::water_chain;

struct CudaMp2 {
    cuda::scf::RHF hf;
    cuda::scf::MP2 mp2;
    explicit CudaMp2(std::size_t budget)
        : hf{cpu::scf::BasisSet::STO3G, 0,   wc::kScfTol,
             wc::kMaxIterations,        0.0, false},
          mp2{hf, budget} {}
};

wc::Result cpu_mp2(cpu::Frame frame) {
    cpu::scf::RHF hf{cpu::scf::BasisSet::STO3G, 0, wc::kScfTol,
                     wc::kMaxIterations};
    hf.init_guess = cpu::scf::InitGuess::Hcore;
    hf.damping_factor = 0;
    hf.diis_start_iter = 1;
    hf.diis_max_vectors = 8;
    cpu::scf::MP2<cpu::scf::RHF> mp2{hf};
    return mp2.calc_energy(frame);
}

ATV_PERF_CASE(s, {"scf.mp2",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "complete CUDA RHF + canonical MP2 call, STO-3G water chain",
                  {"cold", "warm"},
                  0.03,
                  1e-4}) {
    const int waters = s.size(4);
    if (waters < 1 || waters > 32)
        throw UsageError("--size must be in [1, 32]");
    const double budget_mb = s.param_number("workspace_mb", 4096);
    if (!(budget_mb >= 128 && budget_mb <= 65536))
        throw UsageError("--param workspace_mb must be in [128, 65536]");
    const auto budget = static_cast<std::size_t>(budget_mb * 1024 * 1024);
    const double planned = wc::planned_bytes(7 * waters);
    ATV_CUDA_CHECK(cudaFree(nullptr));
    std::size_t free_before = 0, total = 0;
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    if (planned > double(budget))
        throw UsageError("planned workspace exceeds --param workspace_mb");
    if (planned > 0.8 * double(free_before))
        throw UsageError("planned workspace exceeds 80% of free device memory");

    const auto prototype = wc::make(waters);
    const bool cold = wc::cold(s.variant());
    const int calls = s.repeats();
    std::vector<cpu::Frame> frames(static_cast<std::size_t>(calls), prototype);
    std::vector<std::unique_ptr<CudaMp2>> methods;
    for (int k = 0; k < (cold ? calls : 1); ++k)
        methods.push_back(std::make_unique<CudaMp2>(budget));
    s.warmup([&] {
        auto f = prototype;
        if (cold) {
            CudaMp2 m{budget};
            m.mp2.calc_energy(f);
        } else {
            methods.front()->mp2.calc_energy(f);
        }
        ATV_CUDA_CHECK(cudaDeviceSynchronize());
    });
    std::size_t next = 0;
    wc::Result last{};
    double iterations = 0;
    s.measure(1, "call", [&] {
        auto& m = *methods[cold ? next : 0];
        last = m.mp2.calc_energy(frames[next++]);
        ATV_CUDA_CHECK(cudaDeviceSynchronize());
        iterations += m.hf.iterations();
    });
    std::size_t free_after = 0;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    wc::require(last);
    s.metric("scf_iterations", iterations, "count");
    s.metric("nao", 7 * waters, "count");
    s.metric("planned_workspace_bytes", planned, "bytes");
    s.metric("device_free_before_bytes", double(free_before), "bytes");
    s.metric("device_free_after_bytes", double(free_after), "bytes");

    const auto ref = cpu_mp2(prototype);
    wc::require(ref);
    constexpr const char* why =
        "cpu::scf RHF + MP2 on the same chain; both SCFs converge to 1e-10, "
        "from different guesses and stopping criteria";
    s.check_cpu_twin("e_tot", last.e_tot, ref.e_tot, wc::kEnergyTolHa, 0.0,
                     "Ha", why);
    s.check_cpu_twin("e_corr", last.e_corr, ref.e_corr, wc::kEnergyTolHa, 0.0,
                     "Ha", why);
    s.check_cpu_twin("e_os", last.e_corr_os, ref.e_corr_os, wc::kEnergyTolHa,
                     0.0, "Ha", why);
    s.check_cpu_twin("e_ss", last.e_corr_ss, ref.e_corr_ss, wc::kEnergyTolHa,
                     0.0, "Ha", why);
    wc::check_pins(s, last, waters);
}

} // namespace
