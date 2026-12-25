/// @file benchmarks/perf/scf/cam_cpu.cpp
/// @brief Time semilocal CAM on a resident CPU spin grid.
#include "cam_grid.h"
#include <vector>

#include "../harness/perf.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace {
using namespace ATV::cpu::xc;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.cam-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "CAM-B3LYP scalar energy and five derivatives",
                  {"polarized"},
                  0.03,
                  1e-4}) {
    const cam::Grid grid(s.size(65536));
    const auto n = grid.n;
    std::vector<XCOutput> out(n);
    auto evaluate = [&] {
#pragma omp parallel for num_threads(s.threads()) schedule(static)
        for (int i = 0; i < n; ++i) {
            const auto& x = grid.data;
            out[i] = evaluate_xc(XCType::CAMB3LYP, x[i], x[n + i], x[2 * n + i],
                                 x[3 * n + i], x[4 * n + i]);
        }
    };
    s.warmup(evaluate);
    s.measure(n, "point", evaluate);
    grid.check(s, out[0].vrho_beta, out[1].vrho_alpha, out[2].vsigma_bb);
}

} // namespace
