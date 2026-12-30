#include "atomiverse/cpu/scf/rt_td.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "uhf_tda.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

// H122+ STO-3G doublet, fresh UHF, impulse along the H-H bonds (+z).
// atv_perf run --case scf.rt-tdhf-uhf-cpu --size 122 --steps 100 --threads 1 --warmup 0 --repeats 1
// Python: atv.scf.RTTDHF(hf, 0.02, 100, [0., 0., 0.001], stride=6).run(frame)
// AMD EPYC 9655, one thread pinned to the same core, best of five alternating calls after warm-up.
// Native 4.13956 s, Python 4.14822 s, PySCF 2.15.1 UHF with full-density midpoint 97.8213 s.
ATV_PERF_CASE(s, {"scf.rt-tdhf-uhf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Fresh UHF and coupled real-time TDHF on an STO-3G hydrogen chain cation",
                  {"warm"}})
{
    const int atoms = s.size(122);
    const auto steps = s.steps(100);
    const auto prototype = uhf_tda::hydrogen_chain(atoms);
    auto run = [&] {
        auto frame = prototype;
        UHF hf(BasisSet::STO3G, atoms / 2, atoms / 2 - 1, 1, 1e-11, 500);
        hf.set_init_guess(InitGuess::MINAO);
        hf.set_max_memory_mb(16000);
        hf.set_diis(8, 1);
        hf.set_damping(0.);
        const auto trace = RTTDHF(hf, .02, steps, {0., 0., .001}, false, 6).run(frame);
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
