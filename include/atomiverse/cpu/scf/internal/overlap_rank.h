#pragma once

#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::scf::internal
{
/// Positive definiteness of S - (tau + margin) I certifies every eigenvalue
/// exceeds tau. Scale the roundoff guard by max S_ii for unnormalized AOs.
/// The caller resolves an inconclusive test (including ties) spectrally.
inline bool full_overlap_rank(const RealMatrix& metric, double threshold)
{
    const int n = static_cast<int>(metric.shape(0));
    double scale = 1.;
    for (int i = 0; i < n; ++i)
        scale = std::max(scale, metric(i, i));
    const double margin = 16 * std::numeric_limits<double>::epsilon() * n * n * scale;
    RealMatrix shifted = metric;
    for (int i = 0; i < n; ++i)
        shifted(i, i) -= threshold + margin;
    int info = 0;
    dpotrf_("L", &n, shifted.data(), &n, &info);
    if (info < 0)
        throw std::logic_error("Invalid Cholesky argument for overlap rank");
    return info == 0;
}
} // namespace ATV::cpu::scf::internal
