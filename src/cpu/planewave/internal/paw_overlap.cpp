#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"

namespace ATV::cpu::pw::internal
{
namespace
{
constexpr double one[] = {1, 0}, zero[] = {0, 0};
}

void ProjectorPanel::project(const Scalar* vectors, int ng, int first, int count)
{
    const int np = static_cast<int>(coupling.size());
    coefficients.resize(static_cast<std::size_t>(first + count) * np);
    zgemm_("C", "N", &np, &count, &ng, one, reinterpret_cast<const double*>(beta.data()), &ng,
           reinterpret_cast<const double*>(vectors), &ng, zero,
           reinterpret_cast<double*>(coefficients.data() + static_cast<std::ptrdiff_t>(first) * np), &np);
}

// B M B†V. The real symmetric blocks multiply both parts of each overlap.
// S and H use the same coefficients throughout orthogonalization and restart.
void ProjectorPanel::add(Scalar* images, int ng, int first, int count, bool metric)
{
    const int np = static_cast<int>(coupling.size());
    weighted.resize(static_cast<std::size_t>(np) * count);
    int offset = 0;
    for (const auto& block : blocks)
    {
        const auto& matrix = metric ? block.q : block.d;
        const int n = block.size;
        for (int b = 0; b < count; ++b)
        {
            linalg::internal::gemm(
                'N', 'N', 2, n, n, 1,
                reinterpret_cast<const double*>(coefficients.data() + offset +
                                                static_cast<std::ptrdiff_t>(np) * (first + b)),
                2, matrix.data(), n, 0,
                reinterpret_cast<double*>(weighted.data() + offset + static_cast<std::ptrdiff_t>(np) * b), 2);
        }
        offset += n;
    }
    zgemm_("N", "N", &ng, &count, &np, one, reinterpret_cast<const double*>(beta.data()), &ng,
           reinterpret_cast<const double*>(weighted.data()), &np, one, reinterpret_cast<double*>(images), &ng);
}

int ProjectorPanel::orthogonalize(std::vector<Scalar>& basis, std::vector<Scalar>& metric, int ng, int first, int end,
                                  bool real_bloch, std::vector<int>* dropped)
{
    if (end <= first)
    {
        return first;
    }
    metric.resize(basis.size());
    auto* start = basis.data() + static_cast<std::ptrdiff_t>(first) * ng;
    std::copy_n(start, (end - first) * ng, metric.data() + static_cast<std::ptrdiff_t>(first) * ng);
    project(start, ng, first, end - first);
    add(metric.data() + static_cast<std::ptrdiff_t>(first) * ng, ng, first, end - first, true);
    return orthonormalize(basis, ng, first, end, overlaps, real_bloch, 1e-24, dropped, metric, coefficients);
}
} // namespace ATV::cpu::pw::internal
