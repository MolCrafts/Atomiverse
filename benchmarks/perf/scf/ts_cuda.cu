#include "atomiverse/cuda/scf/tkatchenko_scheffler.cuh"
#include "ts.h"
namespace {
using namespace ATV;
using namespace atv_perf;
ATV_PERF_CASE(s, {"scf.ts-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "RHF and relaxed TS forces on an isolated STO-3G water chain",
                  {"warm"},
                  0.03,
                  1e-4}) {
    // TS reuses the bare gradient at unchanged coordinates.
    water_chain::measure_ts<cuda::scf::RHF, cuda::scf::TkatchenkoScheffler>(
        s, [](auto& hf, auto& frame) { hf.calc_forces(frame); });
}
} // namespace
