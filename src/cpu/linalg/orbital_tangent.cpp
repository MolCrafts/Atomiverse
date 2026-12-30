/// @file src/cpu/linalg/orbital_tangent.cpp
/// @brief Implementation of the S-metric orbital primitives (see header).

#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/blas_threads.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/core/xmath.hpp>

namespace ATV::cpu::linalg
{

namespace
{

using xt::linalg::dot;
using Cplx = std::complex<double>;

} // namespace

RealMatrix s_tangent(const RealMatrix& C, const RealMatrix& S, const RealMatrix& d)
{
    // (I - C C^T S) d  =>  C^T S (result) = 0  (uses C^T S C = I).
    return d - dot(C, dot(xt::transpose(C), dot(S, d)));
}

RealMatrix band_gradient(const RealMatrix& H, const RealMatrix& S, const RealMatrix& C, double occ)
{
    // Factor 2*occ: closed-shell occ=2 → 4 H C (P=2CCᵀ); UKS occ=1 → 2 H C.
    const RealMatrix W = (2.0 * occ) * dot(H, C);
    // (I - S C C^T) W
    return W - dot(S, dot(C, dot(xt::transpose(C), W)));
}

RealMatrix lowdin_orthonormalize(const RealMatrix& C, const RealMatrix& S)
{
    const RealMatrix G = dot(xt::transpose(C), dot(S, C)); // no x no, SPD
    const RealMatrix Ginvhalf = sym_function(G, [](double t) { return 1.0 / std::sqrt(t); });
    return dot(C, Ginvhalf);
}

// ── Complex (Bloch) twins ──────────────────────────────────────────────────

namespace
{
// The column-major view of the output is C^T = B^T op(A^T). Each task
// writes whole rows of C, so it needs neither a temporary nor a reduction.
// With an adjoint, a row of the left operand starts at a column of A.
CplxMatrix orbital_product(const CplxMatrix& A, const CplxMatrix& B, char op)
{
    const int stride = static_cast<int>(A.shape(1));
    const int rows = static_cast<int>(A.shape(op == 'N' ? 0 : 1));
    const int depth = static_cast<int>(A.shape(op == 'N' ? 1 : 0));
    const int cols = static_cast<int>(B.shape(1));
    if (rows == 0 || depth == 0 || cols == 0)
        return xt::zeros<Cplx>({rows, cols});

    auto C = CplxMatrix::from_shape({static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)});
    const auto panel = [=, a = A.data(), b = B.data(), c = C.data()](std::size_t first, int count) {
        const double one[2] = {1., 0.};
        const double zero[2] = {0., 0.};
        const auto* left = a + first * (op == 'N' ? stride : 1);
        zgemm_("N", &op, &cols, &count, &depth, one, reinterpret_cast<const double*>(b), &cols,
               reinterpret_cast<const double*>(left), &stride, zero, reinterpret_cast<double*>(c + first * cols),
               &cols);
    };
#if defined(_OPENMP) && _OPENMP >= 201511
    // A team distributing k points can also share the work within each
    // point. Use tasks on that team only when BLAS itself runs serially.
    // Keep the full contraction length and join before returning C.
    constexpr int block = 32;
    if (rows > block && static_cast<double>(rows) * cols * depth >= 1048576 && omp_in_parallel() &&
        internal::blas_thread_count() == 1)
    {
#pragma omp taskloop grainsize(1)
        for (int i = 0; i < rows; i += block)
            panel(i, std::min(block, rows - i));
        return C;
    }
#endif
    panel(0, rows);
    return C;
}
} // namespace

CplxMatrix c_mul(const CplxMatrix& A, const CplxMatrix& B) { return orbital_product(A, B, 'N'); }

CplxMatrix c_dagger_mul(const CplxMatrix& A, const CplxMatrix& B) { return orbital_product(A, B, 'C'); }

CplxMatrix s_tangent_k(const CplxMatrix& C, const CplxMatrix& S, const CplxMatrix& d)
{
    // (I − C C† S) d
    return d - c_mul(C, c_dagger_mul(C, c_mul(S, d)));
}

CplxMatrix band_gradient_k(const CplxMatrix& H, const CplxMatrix& S, const CplxMatrix& C, double occ)
{
    const CplxMatrix W = (2.0 * occ) * c_mul(H, C);
    // (I − S C C†) W
    return W - c_mul(S, c_mul(C, c_dagger_mul(C, W)));
}

CplxMatrix lowdin_orthonormalize_k(const CplxMatrix& C, const CplxMatrix& S)
{
    const CplxMatrix G = c_dagger_mul(C, c_mul(S, C));
    const CplxMatrix Ginvhalf = herm_function(G, [](double t) {
        if (!(t > 1e-16))
            throw std::runtime_error("lowdin_orthonormalize_k: non-positive metric eigenvalue");
        return 1.0 / std::sqrt(t);
    });
    return c_mul(C, Ginvhalf);
}

} // namespace ATV::cpu::linalg
