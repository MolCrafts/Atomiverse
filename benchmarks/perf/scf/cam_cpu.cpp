/// @file benchmarks/perf/scf/cam_cpu.cpp
/// @brief Replicate the three CAM boundary probes in a resident CPU grid.
#include <array>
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
    using Input = std::array<double, 5>;
    // pin_cam_xc.py records 7, 8, 9, including rounded Cartesian dot products.
    constexpr Input probes[] = {
        {0.4, 0, 0.052500000000000012, 0, 0},
        {0, 0.4, 0, 0, 0.052500000000000012},
        {0.5, 1e-8, 0.017400000000000002, -9.0000000000000012e-11, 6e-18}};
    const int n = s.size(65536);
    if (n < 1)
        throw UsageError("CAM needs a positive point count");
    std::vector<Input> grid(n);
    std::vector<XCOutput> out(n);
    for (int i = 0; i < n; ++i)
        grid[i] = probes[i % 3];
    auto evaluate = [&] {
#pragma omp parallel for num_threads(s.threads()) schedule(static)
        for (int i = 0; i < n; ++i) {
            const auto& [a, b, aa, ab, bb] = grid[i];
            out[i] = evaluate_xc(XCType::CAMB3LYP, a, b, aa, ab, bb);
        }
    };
    s.warmup(evaluate);
    s.measure(n, "point", evaluate);
    s.check_oracle("vacant_spin", out[0].vrho_beta, -0.25544600809504753, 1e-12,
                   1e-12, "Ha",
                   "PySCF 2.15.1 / LibXC 7.2.2 pin_cam_xc.py record 7");
}

} // namespace
