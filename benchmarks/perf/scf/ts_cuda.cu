#include "atomiverse/cuda/scf/tkatchenko_scheffler.cuh"
#include "water_chain.h"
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
    const int waters = s.size(4);
    if (waters < 1)
        throw UsageError("positive water count required");
    auto frame = water_chain::make(waters);
    frame.box = cpu::Box{};
    cuda::scf::RHF hf(cpu::scf::BasisSet::STO3G, 0, water_chain::kScfTol,
                      water_chain::kMaxIterations);
    cuda::scf::TkatchenkoScheffler ts(hf, .94, 20);
    auto run = [&] {
        // TS reuses the bare gradient at unchanged coordinates.
        hf.forces(frame);
        ts.run(frame);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    if (!std::isfinite(ts.correction.energy))
        throw std::runtime_error("nonfinite TS energy");
    s.metric("atoms", 3 * waters, "count");
    s.metric("iterations", hf.iterations(), "count");
    s.metric("grid_points", ts.grid_points, "count");
    s.metric("nao", 7 * waters, "count");
    s.metric("occupied_virtual", 10 * waters * waters, "count");
}
} // namespace
