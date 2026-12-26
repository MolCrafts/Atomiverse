/// @file benchmarks/perf/scf/cam_grid.h
/// @brief Common collinear spin grid for resident CAM kernel timings.
#pragma once
#include "../harness/perf.h"
#include <array>
#include <cmath>
#include <vector>

namespace atv_perf::cam {
struct Grid {
    int n;
    std::vector<double> data;
    explicit Grid(int count) : n(count) {
        using Input = std::array<double, 5>;
        // pin_cam_xc.py records 7, 8, 9, including rounded Cartesian dot products.
        constexpr Input probes[] = {
            {0.4, 0, 0.052500000000000012, 0, 0},
            {0, 0.4, 0, 0, 0.052500000000000012},
            {0.5, 1e-8, 0.017400000000000002, -9.0000000000000012e-11, 6e-18}};

        if (n < 3)
            throw UsageError("CAM needs at least three points");
        data.resize(5ull * n);
        // Sample two unequal Gaussian spin densities along a radius in
        // Bohr. Their analytic gradients span core and dilute tail points.
        for (int i = 0; i < n; ++i) {
            const double r = 5.0 * i / n;
            const double a = 0.5 * std::exp(-r * r),
                         b = 0.4 * std::exp(-1.5 * r * r);
            const double da = -2 * r * a, db = -3 * r * b;
            const Input point =
                i < 3 ? probes[i] : Input{a, b, da * da, da * db, db * db};
            for (size_t k = 0; k < point.size(); ++k)
                data[k * n + i] = point[k];
        }
    }
    void check(Session& s, double beta, double alpha, double bb) const {
        constexpr auto source =
            "PySCF 2.15.1 / LibXC 7.2.2 pin_cam_xc.py records 7-9";
        s.check_oracle("vacant_spin", beta, -0.2554460080950475, 1e-12, 1e-12,
                       "Ha", source);
        s.check_oracle("swapped_spin", alpha, -0.25544600809504747, 1e-12,
                       1e-12, "Ha", source);
        s.check_oracle("dilute_spin", bb, -1829257.7833829562, 1e-12, 1e-12,
                       "Ha Bohr^5", source);
    }
};
} // namespace atv_perf::cam
