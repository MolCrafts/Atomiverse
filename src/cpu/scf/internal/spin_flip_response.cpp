#include "atomiverse/cpu/scf/internal/spin_flip_response.h"

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::scf::internal
{
namespace
{
// Bound AO scratch independently of the number of Davidson directions.
constexpr int panel = 8;
} // namespace

RealVector SpinFlipResponse::diagonal() const
{
    RealVector result = gaps_;
    int offset = 0;
    for (const auto& [o, v] : {forward_, reverse_})
    {
        if (offset == static_cast<int>(gaps_.size()))
            break;
        const int n = static_cast<int>(o.shape(0));
        const int no = static_cast<int>(o.shape(1));
        const int nv = static_cast<int>(v.shape(1));
        const auto& left = no < nv ? o : v;
        const auto& right = no < nv ? v : o;
        RealMatrix tmp = xt::empty<double>({n, std::max(no, nv)});
        for (int first = 0; first < std::min(no, nv); first += panel)
        {
            const int count = std::min(panel, std::min(no, nv) - first);
            std::vector<RealMatrix> density(count);
            std::vector<RealMatrix> coulomb(count);
            std::vector<JKRequest> requests(count);
            for (int k = 0; k < count; ++k)
            {
                density[k].resize({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
                const auto* c = &left(0, first + k);
                linalg::internal::gemm('N', 'T', n, n, 1, 1., c, n, c, n, 0., density[k].data(), n);
                requests[k] = {&density[k], &coulomb[k], nullptr};
            }
            // J is only a way to obtain (ii|aa), never a response vertex.
            jk_.compute(requests);
            for (int k = 0; k < count; ++k)
            {
                linalg::internal::gemm('N', 'N', n, std::max(no, nv), n, 1., coulomb[k].data(), n, right.data(), n, 0.,
                                       tmp.data(), n);
                for (int r = 0; r < std::max(no, nv); ++r)
                {
                    double integral = 0;
                    for (int mu = 0; mu < n; ++mu)
                        integral += right(mu, r) * tmp(mu, r);
                    result(offset + (no < nv ? (first + k) * nv + r : r * nv + first + k)) -= integral;
                }
            }
        }
        offset += no * nv;
    }
    return result;
}

void SpinFlipResponse::apply(const RealMatrix& trials, RealMatrix& images, int first, int last) const
{
    using linalg::internal::gemm;
    const auto& [o, v] = forward_;
    const auto& [r, s] = reverse_;
    const int n = static_cast<int>(o.shape(0));
    const int no = static_cast<int>(o.shape(1));
    const int nv = static_cast<int>(v.shape(1));
    const int nr = static_cast<int>(r.shape(1));
    const int ns = static_cast<int>(s.shape(1));
    const int p = no * nv;
    const bool coupled = static_cast<int>(gaps_.size()) > p;
    RealMatrix tmp = xt::empty<double>({n, std::max(no, nr)});
    for (int begin = first; begin < last; begin += panel)
    {
        const int count = std::min(panel, last - begin);
        std::vector<RealMatrix> density(count);
        std::vector<RealMatrix> exchange(count);
        std::vector<JKRequest> requests(count);
        for (int k = 0; k < count; ++k)
        {
            // P = O X Vᵀ + S Yᵀ Rᵀ. Keep P nonsymmetric. In column-major
            // storage the contiguous trial blocks are Xᵀ and Yᵀ.
            density[k].resize({o.shape(0), o.shape(0)});
            gemm('N', 'N', n, no, nv, 1., v.data(), n, &trials(0, begin + k), nv, 0., tmp.data(), n);
            gemm('N', 'T', n, n, no, 1., o.data(), n, tmp.data(), n, 0., density[k].data(), n);
            if (coupled)
            {
                gemm('N', 'N', n, nr, ns, 1., s.data(), n, &trials(p, begin + k), ns, 0., tmp.data(), n);
                gemm('N', 'T', n, n, nr, 1., tmp.data(), n, r.data(), n, 1., density[k].data(), n);
            }
            requests[k] = {&density[k], nullptr, &exchange[k]};
        }
        jk_.compute(requests);
        for (int k = 0; k < count; ++k)
        {
            const int j = begin + k;
            for (std::size_t i = 0; i < gaps_.size(); ++i)
                images(i, j) = gaps_(i) * trials(i, j);
            // One K(P) supplies both exchange projections since K(Pᵀ) = K(P)ᵀ.
            gemm('T', 'N', n, no, n, -1., exchange[k].data(), n, o.data(), n, 0., tmp.data(), n);
            gemm('T', 'N', nv, no, n, 1., v.data(), n, tmp.data(), n, 1., &images(0, j), nv);
            if (coupled)
            {
                gemm('N', 'N', n, nr, n, -1., exchange[k].data(), n, r.data(), n, 0., tmp.data(), n);
                gemm('T', 'N', ns, nr, n, 1., s.data(), n, tmp.data(), n, 1., &images(p, j), ns);
            }
        }
    }
}

SpinFlipModes::SpinFlipModes(RealMatrix h, std::span<const int> metric)
{
    const int n = static_cast<int>(metric.size());
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
            h(i, j) *= metric[i];
    }
    linalg::eig_nonsymmetric(h, real, imag, &vectors, "SfTDHF::solve");
    for (int j = 0; j < n;)
    {
        if (!std::isfinite(real(j)) || !std::isfinite(imag(j)))
            throw std::runtime_error("SfTDHF: nonfinite eigenvalue");
        const int width = imag(j) == 0. ? 1 : 2;
        double norm = 0.;
        for (int col = j; col < j + width; ++col)
        {
            for (int i = 0; i < n; ++i)
                norm += metric[i] * vectors(i, col) * vectors(i, col);
        }
        if (!std::isfinite(norm))
            throw std::runtime_error("SfTDHF: nonfinite eigenvector");
        if (real(j) > 1e-8 && std::abs(imag(j)) <= 1e-9 && norm > 1e-10)
        {
            physical.insert(physical.end(), width, j);
            for (int col = j; col < j + width; ++col)
            {
                for (int i = 0; i < n; ++i)
                    vectors(i, col) /= std::sqrt(norm);
            }
        }
        j += width;
    }
    std::ranges::stable_sort(physical, [&](int a, int b) { return real(a) < real(b); });
}
} // namespace ATV::cpu::scf::internal
