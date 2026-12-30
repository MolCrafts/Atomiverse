#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cuda/scf/tdhf.cuh"
#include "water_chain.h"
#include <chrono>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.tdhf-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Paired RHF and lowest singlet RPA on a STO-3G water chain",
                  {"warm"},
                  0.03,
                  1e-4})
{
    int n = s.size(7);
    if (n < 1 || n > 30)
        throw UsageError("expected 1 to 30 waters within the Cartesian AO limit");
    auto frame = water_chain::make(n);
    auto device_frame = frame;
    constexpr auto basis = cpu::scf::BasisSet::STO3G;
    cpu::scf::RHF host{basis, 0, 1e-12, 200};
    host.set_convergence(1e-12, 1e-12);
    cuda::scf::RHF device{basis, 0, 1e-12, 200};
    device.set_compute_force(false);
    cpu::scf::TDHF<cpu::scf::RHF> cpu_response{host};
    cuda::scf::TDHF<cuda::scf::RHF> gpu_response{device};
    double cpu_total = 0;
    double gpu_total = 0;
    double cpu_time = 0;
    double gpu_time = 0;
    double ref = 0;
    double value = 0;
    auto run = [](auto& mf, auto& input, auto& response, double& total, double& elapsed) {
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        mf.calc_energy(input);
        if (!mf.converged())
            throw std::runtime_error("RHF failed");
        auto middle = Clock::now();
        auto result = response.solve(1);
        auto end = Clock::now();
        total += std::chrono::duration<double>(end - start).count();
        elapsed += std::chrono::duration<double>(end - middle).count();
        return result.energy_ev.front();
    };
    auto pair = [&] {
        ref = run(host, frame, cpu_response, cpu_total, cpu_time);
        value = run(device, device_frame, gpu_response, gpu_total, gpu_time);
    };
    s.warmup(pair);
    cpu_total = gpu_total = cpu_time = gpu_time = 0;
    s.measure(1, "pair", pair);
    s.metric("cpu_response", cpu_time / s.repeats(), "s");
    s.metric("cuda_response", gpu_time / s.repeats(), "s");
    s.metric("cpu_total", cpu_total / s.repeats(), "s");
    s.metric("cuda_total", gpu_total / s.repeats(), "s");
    s.metric("nao", 7 * n, "count");
    s.metric("occupied", 5 * n, "count");
    s.metric("virtual", 2 * n, "count");
    s.metric("pairs", 10 * n * n, "count");
    s.check_cpu_twin("singlet", value, ref, 0, 1e-9, "eV", "Lowest RHF singlet on the same water chain");
}
} // namespace
