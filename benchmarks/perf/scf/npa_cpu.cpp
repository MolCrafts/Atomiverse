#include "atomiverse/cpu/scf/npa.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"

namespace {
using namespace ATV::cpu::scf;
using namespace atv_perf;

ATV_PERF_CASE(
    s, {"scf.npa-cpu",
        Backend::cpu,
        Scope::warm_e2e,
        "RHF natural populations and matched SCF baseline, STO-3G water chain",
        {"npa", "scf"},
        0.03,
        1e-4}) {
    const int waters = s.size(4);
    if (waters < 1 || waters > 32)
        throw UsageError("--size must be in [1, 32]");
    auto frame = water_chain::make(waters);
    RHF hf{BasisSet::STO3G, 0, 1e-12, water_chain::kMaxIterations};
    hf.conv_tol_grad = 1e-8;
    NPA property{hf};
    const bool baseline = s.variant() == "scf";
    auto run = [&] {
        hf.reset_history();
        if (baseline)
            hf.run(frame);
        else
            property.run(frame);
        if (!hf.has_result())
            throw std::runtime_error("RHF did not converge");
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("atoms", 3 * waters, "count");
    s.metric("nao", 7 * waters, "count");
    s.metric("occupied_per_spin", 5 * waters, "count");
}
} // namespace
