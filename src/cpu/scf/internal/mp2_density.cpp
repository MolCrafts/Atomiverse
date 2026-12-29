/// @brief Unrelaxed canonical MP2 energy densities in the reference AO basis.
#include "atomiverse/cpu/scf/internal/mp2_density.h"

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include <algorithm>
#include <array>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal
{
using Spin = SlaterDeterminant::Spin;
using Tensor = xt::xtensor<double, 4>;
using Matrix = xt::xtensor<double, 2>;

SpinOrbitals::SpinOrbitals(const SlaterDeterminant& det, SlaterDeterminant::Spin spin)
    : C(det.coefficients(spin)), eps(det.orbital_energies(spin)), nmo(static_cast<int>(C.shape(1))),
      nocc(det.n_electrons(spin)), nvir(nmo - nocc), Co(xt::view(C, xt::all(), xt::range(0, nocc))),
      Cv(xt::view(C, xt::all(), xt::range(nocc, nmo)))
{
}

/// C X Cᵀ
RealMatrix SpinOrbitals::to_ao(const RealMatrix& X) const
{
    return xt::linalg::dot(C, xt::linalg::dot(X, xt::transpose(C)));
}

/// Unrelaxed correlation density factor · (D + Dᵀ) over the MOs.
RealMatrix unrelaxed_density(const RealMatrix& doo, const RealMatrix& dvv, double factor)
{
    const int nocc = static_cast<int>(doo.shape(0));
    const int nvir = static_cast<int>(dvv.shape(0));
    RealMatrix dm1 = xt::zeros<double>({nocc + nvir, nocc + nvir});
    for (int i = 0; i < nocc; ++i)
    {
        for (int j = 0; j < nocc; ++j)
            dm1(i, j) = factor * (doo(i, j) + doo(j, i));
    }
    for (int a = 0; a < nvir; ++a)
    {
        for (int b = 0; b < nvir; ++b)
            dm1(nocc + a, nocc + b) = factor * (dvv(a, b) + dvv(b, a));
    }
    return dm1;
}

// W = 2t - t(ijba). The last index is contiguous, and each fixed-i
// panel has the second occupied index as its slow dimension.
CorrelationBlocks restricted_correlation(const Tensor& t2, Tensor* transition)
{
    const int no = static_cast<int>(t2.shape(0));
    const int nv = static_cast<int>(t2.shape(2));
    RealMatrix oo = xt::zeros<double>({no, no});
    RealMatrix vv = xt::zeros<double>({nv, nv});
    Tensor w = 2.0 * t2 - xt::transpose(t2, {0, 1, 3, 2});
    if (t2.size() != 0)
    {
        using linalg::internal::gemm;
        const int width = nv * nv;
        for (int i = 0; i < no; ++i)
            gemm('T', 'N', no, no, width, -1., &t2(i, 0, 0, 0), width, &w(i, 0, 0, 0), width, 1., oo.data(), no);
        gemm('N', 'T', nv, nv, no * no * nv, 1., t2.data(), nv, w.data(), nv, 0., vv.data(), nv);
    }
    if (transition)
        *transition = std::move(w);
    return {std::move(oo), std::move(vv)};
}

CorrelationBlocks spin_correlation(const Tensor& same, const Tensor& opposite, Spin spin)
{
    const int no = static_cast<int>(same.shape(0));
    const int nv = static_cast<int>(same.shape(2));
    RealMatrix oo = xt::zeros<double>({no, no});
    RealMatrix vv = xt::zeros<double>({nv, nv});
    using linalg::internal::syrk_lower;
    // The two virtual indices of the antisymmetric amplitude have
    // identical Gram matrices. Use the contiguous last one.
    if (same.size() != 0)
    {
        syrk_lower('T', no, no * nv * nv, -0.5, same.data(), no * nv * nv, 0., oo.data(), no);
        syrk_lower('N', nv, no * no * nv, 0.5, same.data(), nv, 0., vv.data(), nv);
    }
    if (opposite.size() != 0)
    {
        const auto [na, nb, va, vb] = opposite.shape();
        const int ko = static_cast<int>(opposite.size() / no);
        const int kv = static_cast<int>(opposite.size() / nv);
        if (spin == Spin::alpha)
        {
            syrk_lower('T', no, ko, -1., opposite.data(), ko, 1., oo.data(), no);
            // Pack only one occupied slab at a time with alpha virtual last.
            const int rows = static_cast<int>(nb * vb);
            auto slab = Matrix::from_shape({nb * vb, va});
            for (std::size_t i = 0; i < na; ++i)
            {
                for (std::size_t j = 0; j < nb; ++j)
                {
                    for (std::size_t a = 0; a < va; ++a)
                    {
                        for (std::size_t b = 0; b < vb; ++b)
                            slab(j * vb + b, a) = opposite(i, j, a, b);
                    }
                }
                syrk_lower('N', nv, rows, 1., slab.data(), nv, 1., vv.data(), nv);
            }
        }
        else
        {
            const int cols = static_cast<int>(va * vb);
            for (std::size_t i = 0; i < na; ++i)
                syrk_lower('T', no, cols, -1., &opposite(i, 0, 0, 0), cols, 1., oo.data(), no);
            syrk_lower('N', nv, kv, 1., opposite.data(), nv, 1., vv.data(), nv);
        }
    }
    for (auto* block : {&oo, &vv})
    {
        for (std::size_t i = 0; i < block->shape(0); ++i)
        {
            for (std::size_t j = 0; j < i; ++j)
                (*block)(j, i) = (*block)(i, j);
        }
    }
    return {std::move(oo), std::move(vv)};
}

namespace
{
struct Density
{
    Density(const SpinOrbitals& orbitals, Matrix reference, const CorrelationBlocks& blocks, double factor)
        : o(orbitals), p(std::move(reference)), d(o.to_ao(unrelaxed_density(blocks.oo, blocks.vv, factor)))
    {
    }
    const SpinOrbitals& o;
    Matrix p, d;
};

// Transform only the reference-double transition (O(n^5)). Add the
// linearized determinant product and its exchange directly in AO space
// (O(n^4)). The real reference and correction matrices are symmetric,
// and simultaneous pair reversal interchanges the two transition terms.
// Thus Γ(q,p,s,r) = Γ(p,q,r,s) even for unlike spins. Each thread owns
// both output blocks for one unordered (p,q) pair.
Tensor pair_density(const Density& left, const Density& right, const Tensor& t, double exchange)
{
    const auto n = left.p.shape(0);
    Tensor x;
    if (t.size() != 0)
    {
        // Expand the larger MO pair first to keep intermediates small.
        // Swapping (ij) with (ab) interchanges the two terms in X + Xᵀ.
        if (t.shape(0) * t.shape(1) > t.shape(2) * t.shape(3))
        {
            x = ao2mo_block(xt::transpose(t, {2, 3, 0, 1}), xt::transpose(left.o.Cv), xt::transpose(right.o.Cv),
                            xt::transpose(left.o.Co), xt::transpose(right.o.Co));
        }
        else
        {
            x = ao2mo_block(t, xt::transpose(left.o.Co), xt::transpose(right.o.Co), xt::transpose(left.o.Cv),
                            xt::transpose(right.o.Cv));
        }
    }
    auto result = Tensor::from_shape({n, n, n, n});
    const double scale = exchange == 0.5 ? 2. : 1.;
    constexpr std::size_t tile = 32;
#pragma omp parallel for schedule(static, 1) if (n >= 32)
    for (std::size_t p = 0; p < n; ++p)
    {
        std::array<double, tile * tile> reversed{};
        for (std::size_t q = 0; q <= p; ++q)
        {
            const double total = left.p(p, q) + left.d(p, q);
            for (std::size_t i = 0; i < n; i += tile)
            {
                const auto rows = std::min(tile, n - i);
                for (std::size_t j = 0; j < n; j += tile)
                {
                    // Read both transition blocks in contiguous rows.
                    const auto cols = std::min(tile, n - j);
                    if (x.size() != 0)
                    {
                        for (std::size_t s = 0; s < cols; ++s)
                            std::copy_n(&x(q, j + s, p, i), rows, reversed.data() + s * tile);
                    }
                    for (std::size_t r = i; r < i + rows; ++r)
                    {
                        for (std::size_t s = j; s < j + cols; ++s)
                        {
                            double v = total * right.p(r, s) + left.p(p, q) * right.d(r, s);
                            if (exchange != 0.)
                            {
                                v -= exchange *
                                     ((left.p(p, s) + left.d(p, s)) * right.p(r, q) + left.p(p, s) * right.d(r, q));
                            }
                            if (x.size() != 0)
                                v += scale * (x(p, r, q, s) + reversed[(s - j) * tile + r - i]);
                            result(p, q, r, s) = v;
                        }
                    }
                    if (p != q)
                    {
                        for (std::size_t s = j; s < j + cols; ++s)
                        {
                            for (std::size_t r = i; r < i + rows; ++r)
                                result(q, p, s, r) = result(p, q, r, s);
                        }
                    }
                }
            }
        }
    }
    return result;
}
} // namespace

MP2DensityResult mp2_density(const IntegralView& ints, const SlaterDeterminant& det, double energy, int order,
                             const ExactJK* cache)
{
    MP2DensityResult result;
    if (order == 2)
        result.rdm2.emplace();
    const SpinOrbitals alpha(det, Spin::alpha);
    if (det.restricted())
    {
        Tensor t;
        Tensor w;
        result.energy = mp2_energy(ints, det, energy, 0, 1., 1., cache, &t);
        const Density a(alpha, det.density_total(), restricted_correlation(t, order == 2 ? &w : nullptr), 1.);
        result.rdm1.emplace_back(a.p + a.d);
        if (result.rdm2)
            result.rdm2->push_back(pair_density(a, a, w, 0.5));
    }
    else
    {
        const SpinOrbitals beta(det, Spin::beta);
        std::array<Tensor, 3> t;
        result.energy = ump2_energy(ints, det, energy, 1., 1., cache, &t);
        const Density a(alpha, det.density(Spin::alpha), spin_correlation(t[0], t[1], Spin::alpha), 0.5);
        const Density b(beta, det.density(Spin::beta), spin_correlation(t[2], t[1], Spin::beta), 0.5);
        result.rdm1.emplace_back(a.p + a.d);
        result.rdm1.emplace_back(b.p + b.d);
        if (result.rdm2)
        {
            result.rdm2->push_back(pair_density(a, a, t[0], 1.));
            result.rdm2->push_back(pair_density(a, b, t[1], 0.));
            result.rdm2->push_back(pair_density(b, b, t[2], 1.));
        }
    }
    return result;
}
} // namespace ATV::cpu::scf::internal
