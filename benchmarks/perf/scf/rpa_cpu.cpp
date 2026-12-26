/// @file benchmarks/perf/scf/rpa_cpu.cpp
/// @brief Full RHF and direct RPA on Cartesian STO-3G water chains.

#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rpa.h"
#include "rpa_benchmark.h"

namespace {
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.rpa-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF + direct RPA, STO-3G water chain",
                  {"warm", "response"},
                  0.03,
                  1e-4}) {
    RHF hf{BasisSet::STO3G, 0, 1e-12, water_chain::kMaxIterations};
    hf.init_guess = InitGuess::Hcore;
    hf.damping_factor = 0;
    hf.diis_start_iter = 1;
    hf.diis_max_vectors = 8;
    measure_rpa(s, hf, DirectRPA<RHF>{hf});
}
} // namespace
