#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"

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

int ProjectorPanel::orthogonalize(std::vector<Scalar>& basis, std::vector<Scalar>& metric, int ng, int first, int end)
{
    if (end <= first)
    {
        return first;
    }
    const int np = static_cast<int>(coupling.size());
    metric.resize(basis.size());
    auto* start = basis.data() + static_cast<std::ptrdiff_t>(first) * ng;
    std::copy_n(start, (end - first) * ng, metric.data() + static_cast<std::ptrdiff_t>(first) * ng);
    project(start, ng, first, end - first);
    add(metric.data() + static_cast<std::ptrdiff_t>(first) * ng, ng, first, end - first, true);
    int rank = first;
    for (int j = first; j < end; ++j)
    {
        auto* v = basis.data() + static_cast<std::ptrdiff_t>(j) * ng;
        auto* sv = metric.data() + static_cast<std::ptrdiff_t>(j) * ng;
        auto* bv = coefficients.data() + static_cast<std::ptrdiff_t>(j) * np;
        for (int pass = 0; pass < 2; ++pass)
        {
            for (int k = 0; k < rank; ++k)
            {
                Scalar dot{};
                for (int g = 0; g < ng; ++g)
                {
                    dot += std::conj(basis[k * ng + g]) * sv[g];
                }
                for (int g = 0; g < ng; ++g)
                {
                    v[g] -= dot * basis[k * ng + g];
                    sv[g] -= dot * metric[k * ng + g];
                }
                for (int i = 0; i < np; ++i)
                {
                    bv[i] -= dot * coefficients[k * np + i];
                }
            }
        }
        double norm = 0;
        for (int g = 0; g < ng; ++g)
        {
            norm += std::real(std::conj(v[g]) * sv[g]);
        }
        if (!std::isfinite(norm) || norm < -1e-20)
        {
            throw std::runtime_error("PAW overlap is not positive definite");
        }
        if (norm < 1e-24)
        {
            continue;
        }
        const double inv = 1 / std::sqrt(norm);
        for (int g = 0; g < ng; ++g)
        {
            basis[rank * ng + g] = inv * v[g];
            metric[rank * ng + g] = inv * sv[g];
        }
        for (int i = 0; i < np; ++i)
        {
            coefficients[rank * np + i] = inv * bv[i];
        }
        ++rank;
    }
    return rank;
}
} // namespace ATV::cpu::pw::internal
