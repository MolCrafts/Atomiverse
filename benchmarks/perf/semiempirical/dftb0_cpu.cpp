/// @file benchmarks/perf/semiempirical/dftb0_cpu.cpp
/// @brief Non-SCC mio water clusters, fresh or retained method per call.
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "dftb0_water.h"

namespace {
using namespace atv_perf;
using ATV::cpu::semiempirical::DFTB0;

ATV_PERF_CASE(s, {"semiempirical.dftb0.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB0 water clusters, --size in molecules",
                  {"energy-cold", "energy-warm", "forces-cold", "forces-warm"},
                  0.03,
                  1e-5}) {
    dftb0_water<DFTB0>(s);
}
} // namespace
