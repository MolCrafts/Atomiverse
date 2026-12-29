/// @file benchmarks/perf/scf/mp4_cpu.cpp
/// @brief Fresh canonical RHF and all-electron MP4(SDTQ) on STO-3G water chains.

#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(
    s, {"scf.mp4-cpu", Backend::cpu, Scope::warm_e2e, "RHF + MP4(SDTQ), STO-3G water chain", {"warm"}, 0.03, 1e-4})
{
    const int waters = s.size(8);
    if (waters < 1)
        throw UsageError("--size must be positive");
    auto frame = water_chain::make(waters);
    RHF hf{BasisSet::STO3G, 0, 1e-12, water_chain::kMaxIterations};
    hf.set_convergence(1e-12, 1e-8);
    hf.set_init_guess(InitGuess::Hcore);
    hf.set_diis(8, 1);
    hf.set_damping(0);
    MP4<RHF> method(hf);
    MP4Result result;
    auto sample = [&] {
        hf.reset_history();
        result = method.calc_energy(frame);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    if (!std::isfinite(result.e_tot) || std::abs(result.e_tot - hf.energy() - result.e_corr) > 1e-10)
        throw std::runtime_error("inconsistent MP4 energy");
    s.metric("nao", 7 * waters, "count");
    s.metric("e_tot", result.e_tot, "Ha");
    s.metric("scf_iterations", hf.iterations(), "count");
}
} // namespace
