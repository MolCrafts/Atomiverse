/// @file benchmarks/perf/semiempirical/dftb2_sk_import_cpu.cpp
/// @brief Isolated urea, 0 K, atomic SCC 1e-10 e. Set ATV_SKF_DIR to the 3ob-3-1 directory.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "urea.h"

#include "atomiverse/core/internal/environment.h"
#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.dftb2-sk-import-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular SKF import and urea cluster forces, --size in molecules",
                  {"urea"},
                  0.03,
                  1e-5})
{
    using namespace ATV::cpu::semiempirical;
    const char* directory = ATV::detail::environment("ATV_SKF_DIR");
    if (!directory)
        throw UsageError("Set ATV_SKF_DIR to the directory of 3ob-3-1 SKF files");
    ATV::cpu::Frame frame(8 * s.size(100));
    place_urea(frame);
    double residual = 0.;
    double charge = 0.;
    auto run = [&] {
        DFTB2 method(SlaterKosterSet(directory), DftbBoundary::cluster);
        method.set_convergence(1e-10);
        method.set_max_iter(300);
        method.calc_forces(frame);
        residual = method.last_scc_residual();
        const auto& q = method.last_charges();
        charge = std::accumulate(q.begin(), q.end(), 0.);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.check_invariant("net_charge", std::abs(charge), 1e-7, "e", "Neutral urea cluster");
    s.check_invariant("charge_residual", residual, 1e-10, "e", "Maximum SCC residual");
}
} // namespace
