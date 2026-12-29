#include "atomiverse/cpu/scf/rt_td.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "uhf_tda.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

// H144+ STO-3G, fresh UHF and coupled midpoint, AMD EPYC 9655, one thread.
// atv_perf run --case scf.rt-tdhf-uhf-cpu --size 144 --steps 20 --threads 1 --repeats 5
// Best of five alternating calls after warm-up: native 3.40367 s, Python 4.47728 s,
// PySCF 2.15.1 UHF with full-density exponential midpoint 82.3481 s.
ATV_PERF_CASE(s, {"scf.rt-tdhf-uhf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Fresh UHF and coupled real-time TDHF on an STO-3G hydrogen chain cation",
                  {"warm"}})
{
    const int atoms = s.size(144);
    const auto steps = s.steps(20);
    const auto prototype = uhf_tda::hydrogen_chain(atoms);
    auto run = [&] {
        auto frame = prototype;
        UHF hf(BasisSet::STO3G, atoms / 2, atoms / 2 - 1, 1, 1e-11, 500);
        hf.set_init_guess(InitGuess::MINAO);
        hf.set_max_memory_mb(16000);
        hf.set_diis(8, 1);
        hf.set_damping(0.);
        const auto trace = RTTDHF(hf, .02, steps, {.003, -.002, .004}, false, 6).run(frame);
        const auto& counts = trace.samples.back().spin_electrons.value();
        if (!(std::abs(counts[0] - hf.n_alpha()) <= 1e-9 && std::abs(counts[1] - hf.n_beta()) <= 1e-9))
            throw std::runtime_error("RTTDHF spin count drift");
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("nao", atoms, "count");
    s.metric("steps_per_call", steps, "count");
}
} // namespace
