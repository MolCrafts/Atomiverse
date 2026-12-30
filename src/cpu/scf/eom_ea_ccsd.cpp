// Nooijen and Bartlett, JCP 102, 3629 (1995). Indices are spatial orbitals.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include "atomiverse/cpu/scf/internal/eom_ea_ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/eom_ip_ccsd_pack.h"

namespace ATV::cpu::scf::internal
{
using linalg::internal::gemm;

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
void ChargedIntermediates::particles(const Tensor& e, const Matrix& s, const Tensor& t, Tensor& w, Tensor& up,
                                     Tensor& down, Tensor& g) const
{
    const int vv = v * v;
    xt::xtensor<double, 4> integrals(t.shape());
    xt::xtensor<double, 4> tau(t.shape());
    for (int k = 0; k < o; ++k)
    {
        for (int l = 0; l < o; ++l)
        {
            for (int c = 0; c < v; ++c)
            {
                for (int d = 0; d < v; ++d)
                {
                    integrals(k, l, c, d) = e(k, o + c, l, o + d);
                    tau(k, l, c, d) = t(k, l, c, d) + s(k, c) * s(l, d);
                    g(k, l, c, d) = 2 * e(k, o + c, l, o + d) - e(k, o + d, l, o + c);
                }
            }
        }
    }
    // Wvvvv(ab,cd) = tau^T(ab,kl) G(kl,cd) plus the bare and T1 terms.
    gemm('N', 'T', vv, vv, o * o, 1, integrals.data(), vv, tau.data(), vv, 0, w.data(), vv);
    for (int virt = 0; virt < v; ++virt)
    {
        for (int particle = 0; particle < v; ++particle)
        {
            for (int c = 0; c < v; ++c)
            {
                for (int d = 0; d < v; ++d)
                {
                    double z = e(o + virt, o + c, o + particle, o + d);
                    for (int k = 0; k < o; ++k)
                    {
                        z -= s(k, particle) * e(k, o + d, o + virt, o + c) +
                             s(k, virt) * e(k, o + c, o + particle, o + d);
                    }
                    w(virt, particle, c, d) += z;
                }
            }
        }
    }
    // Fuse Fov with the antisymmetrized Wvovv for the 2p1h -> 1p block.
    for (int j = 0; j < o; ++j)
    {
        for (int virt = 0; virt < v; ++virt)
        {
            for (int particle = 0; particle < v; ++particle)
            {
                for (int c = 0; c < v; ++c)
                {
                    double y = 2 * e(j, o + particle, o + c, o + virt) - e(j, o + virt, o + c, o + particle);
                    if (virt == c)
                        y += 2 * f(j, particle);
                    if (particle == c)
                        y -= f(j, virt);
                    double z = e(j, o + particle, o + c, o + virt);
                    for (int k = 0; k < o; ++k)
                    {
                        y -= s(k, c) * g(k, j, virt, particle);
                        z -= b(k, j, virt, c) * s(k, particle) + a(k, j, particle, c) * s(k, virt) +
                             f(k, c) * t(k, j, virt, particle);
                        for (int l = 0; l < o; ++l)
                            z += e(k, o + c, l, j) * tau(k, l, virt, particle);
                        for (int d = 0; d < v; ++d)
                        {
                            z += e(k, o + d, o + virt, o + c) * (2 * t(k, j, d, particle) - t(k, j, particle, d)) -
                                 e(k, o + c, o + virt, o + d) * t(k, j, d, particle) -
                                 e(k, o + c, o + particle, o + d) * t(j, k, d, virt);
                        }
                    }
                    for (int d = 0; d < v; ++d)
                        z += w(virt, particle, c, d) * s(j, d);
                    up(j, virt, particle, c) = y;
                    down(j, virt, particle, c) = z;
                }
            }
        }
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
EomEa::EomEa(const xt::xtensor<double, 4>& e, const xt::xtensor<double, 2>& s, const xt::xtensor<double, 4>& doubles,
             const xt::xtensor<double, 1>& eps)
    : o(static_cast<int>(s.shape()[0])), v(static_cast<int>(s.shape()[1])), space(v, o, v), t(doubles),
      diag(space.dimension()), direct({s.size(), s.size()}), exchange(direct.shape()), g(t.shape())
{
    ChargedIntermediates shared(e, s, t, eps);
    const size_t V = v;
    const size_t O = o;
    w.resize({V, V, V, V});
    up.resize({O, V, V, V});
    down.resize(up.shape());
    shared.particles(e, s, t, w, up, down, g);
    shared.complete(e, s);
    loo = std::move(shared.loo);
    lvv = std::move(shared.lvv);
    for (int a = 0; a < v; ++a)
        diag[a] = lvv(a, a);
    for (int j = 0; j < o; ++j)
    {
        for (int a = 0; a < v; ++a)
        {
            for (int b = 0; b < v; ++b)
            {
                double z = diag[a] + diag[b] - loo(j, j) + w(a, b, a, b) +
                           (2 - static_cast<int>(a == b)) * shared.a(j, j, b, b) - shared.b(j, j, a, a) -
                           shared.b(j, j, b, b);
                for (int k = 0; k < o; ++k)
                {
                    z -= g(k, j, a, b) * t(k, j, a, b);
                    direct(j * v + a, k * v + b) = shared.a(k, j, a, b);
                    exchange(j * v + a, k * v + b) = shared.b(k, j, a, b);
                }
                diag[space.index(j, a, b)] = z;
            }
        }
    }
}

EomEa::Vector EomEa::apply(const Vector& x) const
{
    if (x.size() != diag.size())
        throw std::invalid_argument("EA vector dimension");
    const int vv = v * v;
    const int n = o * vv;
    const int width = o * v;
    Vector y(x.size());
    Vector u(o);
    Vector panel(3ULL * n);
    Vector out(2ULL * n);
    const auto* r = x.data() + v;
    auto* z = y.data() + v;
    gemm('T', 'N', v, 1, v, 1, lvv.data(), v, x.data(), v, 0, y.data(), v);
    gemm('N', 'N', v, 1, n, 1, up.data(), v, r, n, 1, y.data(), v);
    gemm('T', 'N', vv, o, vv, 1, w.data(), vv, r, vv, 0, z, vv);
    gemm('T', 'N', n, 1, v, 1, down.data(), v, x.data(), v, 1, z, n);
    gemm('T', 'N', o, 1, n, 1, g.data(), n, r, n, 0, u.data(), o);
    gemm('N', 'N', n, 1, o, -1, t.data(), n, u.data(), o, 1, z, n);
    gemm('N', 'T', vv, o, o, -1, r, vv, loo.data(), o, 1, z, vv);
    gemm('T', 'N', v, width, v, 1, lvv.data(), v, r, v, 1, z, v);
    for (int j = 0; j < o; ++j)
    {
        gemm('N', 'N', v, v, v, 1, r + static_cast<std::ptrdiff_t>(j) * vv, v, lvv.data(), v, 1,
             z + static_cast<std::ptrdiff_t>(j) * vv, v);
    }
    // Columns share one spectator particle. Pack both orders once.
    for (int a = 0; a < v; ++a)
    {
        for (int j = 0; j < o; ++j)
        {
            for (int b = 0; b < v; ++b)
            {
                size_t p = a * width + j * v + b;
                panel[p] = r[j * vv + a * v + b];
                panel[n + p] = r[j * vv + b * v + a];
                panel[2ULL * n + p] = 2 * panel[p] - panel[n + p];
            }
        }
    }
    gemm('T', 'N', width, 2 * v, width, -1, exchange.data(), width, panel.data(), width, 0, out.data(), width);
    gemm('T', 'N', width, v, width, 1, direct.data(), width, panel.data() + 2ULL * n, width, 1, out.data(), width);
    for (int a = 0; a < v; ++a)
    {
        for (int j = 0; j < o; ++j)
        {
            for (int b = 0; b < v; ++b)
            {
                size_t p = a * width + j * v + b;
                z[j * vv + a * v + b] += out[p];
                z[j * vv + b * v + a] += out[n + p];
            }
        }
    }
    return y;
}
EOMEACCSDResult EomEa::solve(int roots) const
{
    return charged_davidson<EOMEACCSDResult>(diag, roots, [this](const Vector& x) { return apply(x); });
}
} // namespace ATV::cpu::scf::internal
