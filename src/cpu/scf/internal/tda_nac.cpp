#include "atomiverse/cpu/scf/internal/tda_nac.h"

#include <cmath>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal
{

RealMatrix cis_overlap(const RealMatrix& m, int o, const RealMatrix& left, const RealMatrix& right)
{
    const int v = static_cast<int>(m.shape()[0]) - o;
    if (o <= 0 || v <= 0 || m.shape()[0] != m.shape()[1] || left.shape()[1] != static_cast<size_t>(v) * o ||
        right.shape()[1] != left.shape()[1])
        throw std::runtime_error("TDA NAC: inconsistent orbital spaces");
    auto occ = xt::range(0, o);
    auto virt = xt::range(o, o + v);
    RealMatrix b = xt::view(m, occ, occ);
    RealMatrix p = xt::view(m, occ, virt);
    RealMatrix q = xt::view(m, virt, occ);
    RealMatrix inv = xt::eye<double>(o);
    std::vector<xt::blas_index_t> pivots(o);
    if (cxxlapack::gesv<xt::blas_index_t>(o, o, b.data(), o, pivots.data(), inv.data(), o) != 0)
        throw std::runtime_error("TDA NAC: singular occupied overlap");
    // Both spins contribute det(B), so pivot signs cancel.
    double logdet = 0;
    for (int i = 0; i < o; ++i)
        logdet += std::log(std::abs(b(i, i)));
    // Singular values of an overlap between orthonormal sets are <= 1.
    if (!(logdet > std::log(1e-8)))
        throw std::runtime_error("TDA NAC: ill-conditioned occupied overlap");
    using xt::linalg::dot;
    const RealMatrix l = dot(q, inv);
    const RealMatrix t = dot(inv, p);
    const RealMatrix w = xt::view(m, virt, virt) - dot(l, p);
    // Row/column replacements in one spin give B^-T Y W^T and
    // L^T <Y,T>. Opposite-spin replacements give another L^T <Y,T>.
    RealMatrix transformed = right;
    RealMatrix y = xt::empty<double>({o, v});
    for (size_t k = 0; k < right.shape()[0]; ++k)
    {
        double projection = 0;
        for (int a = 0; a < v; ++a)
        {
            for (int i = 0; i < o; ++i)
            {
                y(i, a) = right(k, a * o + i);
                projection += y(i, a) * t(i, a);
            }
        }
        const RealMatrix z = dot(xt::transpose(inv), RealMatrix(dot(y, xt::transpose(w))));
        for (int a = 0; a < v; ++a)
        {
            for (int i = 0; i < o; ++i)
                transformed(k, a * o + i) = z(i, a) + 2 * l(a, i) * projection;
        }
    }
    return std::exp(2 * logdet) * dot(left, xt::transpose(transformed));
}

double aligned_difference(const RealMatrix& overlap, int i, int j)
{
    // Above 1/sqrt(2) no other entry in either the row or the column
    // can compete, so the two assignments are unique and disjoint.
    auto match = [&](int row) {
        for (size_t k = 0; k < overlap.shape()[1]; ++k)
        {
            if (std::abs(overlap(row, k)) > 0.8)
                return k;
        }
        throw std::runtime_error("TDA NAC: ambiguous root assignment");
    };
    const auto a = match(i);
    const auto b = match(j);
    return std::copysign(1., overlap(j, b)) * overlap(i, b) - std::copysign(1., overlap(i, a)) * overlap(j, a);
}
} // namespace ATV::cpu::scf::internal
