/// @file benchmarks/perf/scf/mp2_cpu.cpp
/// @brief scf.mp2-cpu: complete CPU RHF + canonical MP2 calls on STO-3G
///        water chains (--size waters, default 4).
///
/// "cold": each sample is the first run of a fresh RHF/MP2 instance
/// (constructed before the samples). "warm": one instance, its density
/// history reset at the start of every call. A sample covers MP2.calc_energy:
/// setup, SCF and correlation; Frame copies are made before the samples.
/// Checks: E_tot, E_corr and its opposite/same-spin parts against the
/// PySCF pins (pyscf_pins.h, waters 1, 2, 4, 8; other sizes unverified).
#include <memory>
#include <vector>

#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
namespace wc = atv_perf::water_chain;

struct CpuMp2
{
    cpu::scf::RHF hf{cpu::scf::BasisSet::STO3G, 0, wc::kScfTol, wc::kMaxIterations};
    std::unique_ptr<cpu::scf::MP2<cpu::scf::RHF>> mp2;
    CpuMp2()
    {
        hf.init_guess = cpu::scf::InitGuess::Hcore;
        hf.damping_factor = 0;
        hf.diis_start_iter = 1;
        hf.diis_max_vectors = 8;
        mp2 = std::make_unique<cpu::scf::MP2<cpu::scf::RHF>>(hf);
    }
};

ATV_PERF_CASE(s, {"scf.mp2-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "complete CPU RHF + canonical MP2 call, STO-3G water chain",
                  {"cold", "warm"},
                  0.03,
                  1e-4})
{
    const int waters = s.size(4);
    if (waters < 1 || waters > 32)
        throw UsageError("--size must be in [1, 32]");
    const auto prototype = wc::make(waters);
    const bool cold = wc::cold(s.variant());
    const int calls = s.repeats();
    std::vector<cpu::Frame> frames(static_cast<std::size_t>(calls), prototype);
    std::vector<std::unique_ptr<CpuMp2>> methods;
    methods.reserve((cold ? calls : 1));
    for (int k = 0; k < (cold ? calls : 1); ++k)
        methods.push_back(std::make_unique<CpuMp2>());
    s.warmup([&] {
        auto f = prototype;
        if (cold)
        {
            CpuMp2 m;
            m.mp2->calc_energy(f);
        }
        else
        { // calls of the reused instance
            methods.front()->hf.reset_history();
            methods.front()->mp2->calc_energy(f);
        }
    });
    std::size_t next = 0;
    wc::Result last{};
    double iterations = 0;
    s.measure(1, "call", [&] {
        auto& m = *methods[cold ? next : 0];
        if (!cold)
            m.hf.reset_history();
        last = m.mp2->calc_energy(frames[next++]);
        iterations += m.hf.iterations();
    });
    wc::require(last);
    s.metric("scf_iterations", iterations, "count");
    s.metric("nao", 7 * waters, "count");
    s.metric("planned_workspace_bytes", wc::planned_bytes(7 * waters), "bytes");
    wc::check_pins(s, last, waters);
}

} // namespace
