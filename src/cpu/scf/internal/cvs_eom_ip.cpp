// Restricted IP equations of Nooijen and Snijders, JCP 102, 1681. ERIs are in
// chemists' order.
#include "atomiverse/cpu/scf/internal/cvs_eom_ip.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include "atomiverse/cpu/scf/internal/eom_ip_ccsd_pack.h"
namespace ATV::cpu::scf::internal
{
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
void ChargedIntermediates::holes(const Tensor& e, const Matrix& s, const Tensor& t, Tensor& w, Tensor& q) const
{
    const int c = static_cast<int>(q.shape()[0]);
    auto tau = [&](int i, int j, int d, int r) { return t(i, j, d, r) + s(i, d) * s(j, r); };
    for (int k = 0; k < o; ++k)
    {
        for (int l = 0; l < o; ++l)
        {
            for (int i = 0; i < o; ++i)
            {
                for (int j = 0; j < o; ++j)
                {
                    double z = e(k, i, l, j);
                    for (int d = 0; d < v; ++d)
                    {
                        z += e(l, o + d, k, i) * s(j, d) + e(k, o + d, l, j) * s(i, d);
                        for (int r = 0; r < v; ++r)
                            z += e(k, o + d, l, o + r) * tau(i, j, d, r);
                    }
                    w(k, l, i, j) = z;
                }
            }
        }
    }
    for (int k = 0; k < c; ++k)
    {
        for (int m = 0; m < v; ++m)
        {
            for (int i = 0; i < o; ++i)
            {
                for (int j = 0; j < o; ++j)
                {
                    double z = e(j, o + m, i, k);
                    for (int l = 0; l < o; ++l)
                    {
                        z -= w(k, l, i, j) * s(l, m);
                        for (int d = 0; d < v; ++d)
                        {
                            z += (2 * e(l, o + d, k, i) - e(k, o + d, l, i)) * t(l, j, d, m) -
                                 e(l, o + d, k, i) * t(j, l, d, m) - e(k, o + d, l, j) * t(l, i, m, d);
                        }
                    }
                    for (int d = 0; d < v; ++d)
                    {
                        z += b(k, i, m, d) * s(j, d) + a(k, j, m, d) * s(i, d) + f(k, d) * t(i, j, d, m);
                        for (int r = 0; r < v; ++r)
                            z += e(k, o + d, o + m, o + r) * tau(i, j, d, r);
                    }
                    q(k, m, i, j) = z;
                }
            }
        }
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
CvsEomIp::CvsEomIp(const xt::xtensor<double, 4>& e, const xt::xtensor<double, 2>& s,
                   const xt::xtensor<double, 4>& doubles, const xt::xtensor<double, 1>& eps, int core)
    : space(static_cast<int>(s.shape()[0]), static_cast<int>(s.shape()[1]), core), t(doubles), o(space.occupied()),
      v(static_cast<int>(s.shape()[1])), c(core), w({s.shape()[0], s.shape()[0], s.shape()[0], s.shape()[0]}),
      q({static_cast<size_t>(c), s.shape()[1], s.shape()[0], s.shape()[0]}),
      g({static_cast<size_t>(space.dimension() - c), s.shape()[1]}), diagonal(space.dimension())
{
    if (c < o && eps(c) - eps(c - 1) <= 1e-9)
        throw std::invalid_argument("CVS boundary splits degenerate occupied orbitals");
    auto ov = [&](int k, int d, int l, int r) { return 2 * e(k, o + d, l, o + r) - e(k, o + r, l, o + d); };

    ChargedIntermediates blocks(e, s, t, eps);
    auto& a = blocks.a;
    auto& b = blocks.b;
    blocks.holes(e, s, t, w, q);
    blocks.complete(e, s);
    loo = std::move(blocks.loo);
    lvv = std::move(blocks.lvv);
    f = std::move(blocks.f);
    h = std::move(blocks.h);
    for (int i = 0; i < c; ++i)
        diagonal[i] = -loo(i, i);
    for (int p = c; p < space.dimension(); ++p)
    {
        auto [d, i, j] = space.unpack(p);
        for (int r = 0; r < v; ++r)
            g(p - c, r) = ov(j, d, i, r);
        diagonal[p] = lvv(d, d) - loo(i, i) - loo(j, j) + w(i, j, i, j) +
                      (2 - static_cast<int>(i == j)) * a(j, j, d, d) - b(j, j, d, d) - b(i, i, d, d);
        for (int r = 0; r < v; ++r)
            diagonal[p] -= g(p - c, r) * t(i, j, r, d);
    }
    // Compact both hole-pair axes in IpAdcSpace order. Each retained
    // element moves to an earlier or equal offset, so forward packing is safe.
    if (c < o)
    {
        const int pairs = (space.dimension() - c) / v;
        auto* dst = w.data();
        for (int row = 0; row < pairs; ++row)
        {
            auto [virt, k, l] = space.unpack(c + row);
            for (int col = 0; col < pairs; ++col)
            {
                auto [d, i, j] = space.unpack(c + col);
                *dst++ = w(k, l, i, j);
            }
        }
    }
    direct.resize({s.size(), s.size()});
    exchange.resize({s.size(), s.size()});
    for (int k = 0; k < o; ++k)
    {
        for (int i = 0; i < o; ++i)
        {
            for (int m = 0; m < v; ++m)
            {
                for (int d = 0; d < v; ++d)
                {
                    direct(i * v + m, k * v + d) = a(k, i, m, d);
                    exchange(i * v + m, k * v + d) = b(k, i, m, d);
                }
            }
        }
    }
}

CvsEomIp::Vector CvsEomIp::apply(const Vector& x) const
{
    int n = space.dimension();
    if (x.size() != static_cast<size_t>(n))
        throw std::invalid_argument("CVS vector dimension");
    Vector y(n);
    Vector u(v);
    linalg::internal::gemm('N', 'N', v, 1, n - c, 1, g.data(), v, x.data() + c, n - c, 0, u.data(), v);
    const int pairs = (n - c) / v;
    linalg::internal::gemm('N', 'N', pairs, v, v, 1, x.data() + c, pairs, lvv.data(), v, 0, y.data() + c, pairs);
    // W(kl,ij) is row-major. Contract all virtual columns at once.
    linalg::internal::gemm('N', 'N', pairs, v, pairs, 1, w.data(), pairs, x.data() + c, pairs, 1, y.data() + c, pairs);
    // Pack all spectator holes of the same partner width together. Each
    // column contains both orientations, followed by the exchange combination.
    const int width = o * v;
    Vector panel(std::size_t{3} * (n - c));
    Vector out(std::size_t{2} * (n - c));
    for (int first : {0, c})
    {
        const int count = first == 0 ? c : o - c;
        if (!count)
            continue;
        const int size = first == 0 ? width : c * v;
        const int block = size * count;
        for (int p = 0; p < block; ++p)
        {
            int i = first + p / size;
            int k = (p % size) / v;
            int d = p % v;
            double r = x[space.index(d, i, k)];
            double rev = x[space.index(d, k, i)];
            panel[p] = r;
            panel[block + p] = rev;
            panel[2 * block + p] = 2 * r - rev;
        }
        linalg::internal::gemm('T', 'N', size, 2 * count, size, -1, exchange.data(), width, panel.data(), size, 0,
                               out.data(), size);
        linalg::internal::gemm('T', 'N', size, count, size, 1, direct.data(), width,
                               panel.data() + std::ptrdiff_t{2} * block, size, 1, out.data(), size);
        for (int p = 0; p < block; ++p)
        {
            int i = first + p / size;
            int k = (p % size) / v;
            int d = p % v;
            y[space.index(d, i, k)] += out[p];
            y[space.index(d, k, i)] += out[block + p];
        }
    }
    for (int i = 0; i < c; ++i)
    {
        for (int k = 0; k < c; ++k)
            y[i] -= loo(k, i) * x[k];
    }
    for (int p = c; p < n; ++p)
    {
        auto [m, i, j] = space.unpack(p);
        if (i < c)
            y[i] += 2 * f(j, m) * x[p];
        if (j < c)
            y[j] -= f(i, m) * x[p];
        double z = 0;
        for (int k = 0; k < c; ++k)
        {
            y[k] += (h(j, i, k, m) - 2 * h(i, j, k, m)) * x[p];
            z -= q(k, m, i, j) * x[k];
        }
        for (int d = 0; d < v; ++d)
            z -= u[d] * t(i, j, d, m);
        for (int k = 0; k < o; ++k)
        {
            if (k < c || j < c)
                z -= loo(k, i) * x[space.index(m, k, j)];
            if (k < c || i < c)
                z -= loo(k, j) * x[space.index(m, i, k)];
        }
        y[p] += z;
    }
    return y;
}

EOMIPCCSDResult CvsEomIp::solve(int roots) const
{
    return charged_davidson<EOMIPCCSDResult>(diagonal, roots, [this](const Vector& x) { return apply(x); });
}
} // namespace ATV::cpu::scf::internal
