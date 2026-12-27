#pragma once
#include <vector>
namespace ATV::cpu::internal {
// Clamped cubic spline. Eliminate the lower diagonal, then solve for
// second derivatives from right to left.
inline std::vector<double> curvature(const std::vector<double>& x,
                                     const std::vector<double>& y, double left,
                                     double right) {
    const auto n = x.size();
    std::vector<double> upper(n), rhs(n);
    auto slope = [&](std::size_t i) {
        return (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
    };
    upper[0] = 0.5;
    rhs[0] = 3 * (slope(0) - left) / (x[1] - x[0]);
    for (std::size_t i = 1; i + 1 < n; ++i) {
        double a = x[i] - x[i - 1], b = x[i + 1] - x[i];
        double diag = 2 * (a + b) - a * upper[i - 1];
        upper[i] = b / diag;
        rhs[i] = (6 * (slope(i) - slope(i - 1)) - a * rhs[i - 1]) / diag;
    }
    rhs.back() =
        (6 * (right - slope(n - 2)) / (x.back() - x[n - 2]) - rhs[n - 2])
        / (2 - upper[n - 2]);
    for (std::size_t i = n - 1; i > 0; --i)
        rhs[i - 1] -= upper[i - 1] * rhs[i];
    return rhs;
}
} // namespace ATV::cpu::internal
