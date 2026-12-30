// One-particle intermediate-state representation through orders 3/2/1.
// Schirmer, Cederbaum & Walter, Phys. Rev. A 28, 1237 (1983).
#include "atomiverse/cpu/scf/internal/ea_adc3.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ea_adc.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_eri.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/misc/xmanipulation.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
using Matrix = EaAdc3::Matrix;
using Tensor = EaAdc3::Tensor;
using Energies = xt::xtensor<double, 1>;
using linalg::internal::gemm;

// Ground-state intermediates used only while building the secular and
// transition blocks. In particle-hole order T[ia,jb]=t[ij,ab], X[ia,jb]=t[ji,ab].
class Expansion
{
  public:
    Expansion(const MoBlocks& eri, const Tensor& t, const Energies& eps)
        : g_(eri), t_(t), eps_(eps), o_(static_cast<int>(t.shape(0))), v_(static_cast<int>(t.shape(2))), p_(o_ * v_),
          direct_(xt::empty<double>({p_, p_})), swapped_(xt::empty<double>({p_, p_})), ladder_(xt::empty_like(t)),
          u_(xt::empty_like(t))
    {
        for (int i = 0; i < o_; ++i)
        {
            for (int a = 0; a < v_; ++a)
            {
                for (int j = 0; j < o_; ++j)
                {
                    for (int b = 0; b < v_; ++b)
                    {
                        direct_(i * v_ + a, j * v_ + b) = t(i, j, a, b);
                        swapped_(i * v_ + a, j * v_ + b) = t(j, i, a, b);
                    }
                }
            }
        }
        spin_ = 2. * direct_ - swapped_;
        second_order();
        const int oo = o_ * o_;
        const int vv = v_ * v_;
        Matrix hole = xt::empty<double>({p_, oo});
        for (int i = 0; i < o_; ++i)
        {
            for (int a = 0; a < v_; ++a)
            {
                for (int l = 0; l < o_; ++l)
                {
                    for (int m = 0; m < o_; ++m)
                    {
                        hole(i * v_ + a, l * o_ + m) = g_.ovoo(l, a, m, i);
                    }
                }
            }
        }
        pairs_.resize({static_cast<std::size_t>(p_), static_cast<std::size_t>(vv)});
        gemm('N', 'N', vv, p_, oo, 1, t_.data(), vv, hole.data(), oo, 0, pairs_.data(), vv);
    }

    void coupling(Matrix& b) const
    {
        // Contract both particle-hole rings against all spectator particles.
        // For row iy and column xa this gives H( ld | xa ) - T( la | xd ).
        const int vv = v_ * v_;
        Matrix exchange = xt::empty<double>({p_, vv});
        for (int l = 0; l < o_; ++l)
        {
            for (int d = 0; d < v_; ++d)
            {
                for (int x = 0; x < v_; ++x)
                {
                    for (int a = 0; a < v_; ++a)
                    {
                        exchange(l * v_ + d, x * v_ + a) = g_.ovvv(l, a, x, d);
                    }
                }
            }
        }
        Matrix first = xt::empty<double>({p_, vv});
        gemm('N', 'N', vv, p_, p_, 1, g_.ovvv.data(), vv, spin_.data(), p_, 0, first.data(), vv);
        gemm('N', 'N', vv, p_, p_, -1, exchange.data(), vv, direct_.data(), p_, 1, first.data(), vv);
        Matrix second = xt::empty<double>({p_, vv});
        gemm('N', 'N', vv, p_, p_, 1, exchange.data(), vv, swapped_.data(), p_, 0, second.data(), vv);
        for (int i = 0; i < o_; ++i)
        {
            for (int x = 0; x < v_; ++x)
            {
                for (int y = 0; y < v_; ++y)
                {
                    for (int a = 0; a < v_; ++a)
                    {
                        auto element = [&](int c, int d) {
                            return g_.ovvv(i, d, c, a) + pairs_(i * v_ + a, c * v_ + d) +
                                   first(i * v_ + d, c * v_ + a) - second(i * v_ + c, d * v_ + a);
                        };
                        b((i * v_ + x) * v_ + y, a) = ea_metric(element(x, y), element(y, x));
                    }
                }
            }
        }
    }

    // Spin traces of the two particle-hole densities. F = T² + X² - (TX+XT)/2.
    // The direct channel is H² with H=2T-X. Both also enter the occupied moments.
    void moments(Matrix& a, Matrix& occupied, Matrix& virt) const
    {
        Matrix h2 = xt::empty<double>({p_, p_});
        gemm('N', 'N', p_, p_, p_, 1, spin_.data(), p_, spin_.data(), p_, 0, h2.data(), p_);
        // 4F = H² + 3X². Accumulate the second product into a copy of H².
        Matrix f = h2;
        gemm('N', 'N', p_, p_, p_, .75, swapped_.data(), p_, swapped_.data(), p_, .25, f.data(), p_);
        const int width = v_ * p_;
        Matrix holes = xt::empty<double>({o_, o_});
        gemm('T', 'N', o_, o_, width, 1, direct_.data(), width, spin_.data(), width, 0, holes.data(), o_);
        Matrix particles = xt::zeros<double>({v_, v_});
        Matrix singles = xt::zeros<double>({o_, v_});
        Matrix delta = xt::zeros<double>({v_, v_});
        for (int i = 0; i < o_; ++i)
        {
            for (int x = 0; x < v_; ++x)
            {
                singles(i, x) = singles_source(t_, i, x) / (eps_(i) - eps_(o_ + x));
            }
            for (int j = 0; j < o_; ++j)
            {
                for (int x = 0; x < v_; ++x)
                {
                    for (int y = 0; y < v_; ++y)
                    {
                        occupied(i, v_ + (j * v_ + x) * v_ + y) =
                            -ea_metric(t_(i, j, x, y) + u_(i, j, x, y), t_(j, i, x, y) + u_(j, i, x, y));
                    }
                }
            }
        }
        virtual_density(delta, particles, virt);
        // The mixed particle-hole traces have the same spectator hole m.
        for (int m = 0; m < o_; ++m)
        {
            const int k = m * v_;
            gemm('T', 'N', v_, v_, p_, 1, &f(k, 0), p_, &g_.exchange(k, 0), p_, 1, delta.data(), v_);
            gemm('T', 'N', v_, v_, p_, -.5, &h2(k, 0), p_, &g_.direct(k, 0), p_, 1, delta.data(), v_);
        }
        for (int x = 0; x < v_; ++x)
        {
            for (int y = 0; y < v_; ++y)
            {
                a(x, y) = one_particle(x, y, singles, holes, particles) + delta(x, y) + delta(y, x);
            }
        }
        occupied_singles(occupied, singles, holes, particles, f, h2);
    }

  private:
    const MoBlocks& g_;
    const Tensor& t_;
    const Energies& eps_;
    int o_, v_, p_;
    Matrix direct_, swapped_, spin_, pairs_;
    Tensor ladder_, u_;

    void second_order()
    {
        const int oo = o_ * o_;
        const int vv = v_ * v_;
        gemm('T', 'N', vv, oo, vv, 1, g_.vvvv.data(), vv, t_.data(), vv, 0, ladder_.data(), vv);
        u_ = ladder_;
        gemm('N', 'N', vv, oo, oo, 1, t_.data(), vv, g_.oooo.data(), oo, 1, u_.data(), vv);
        // Column-major BLAS sees the transpose of each particle-hole matrix.
        Matrix ring = xt::empty<double>({p_, p_});
        Matrix crossed = xt::empty<double>({p_, p_});
        gemm('N', 'N', p_, p_, p_, 1, g_.direct.data(), p_, spin_.data(), p_, 0, ring.data(), p_);
        gemm('N', 'N', p_, p_, p_, -1, g_.exchange.data(), p_, direct_.data(), p_, 1, ring.data(), p_);
        gemm('N', 'N', p_, p_, p_, 1, g_.exchange.data(), p_, swapped_.data(), p_, 0, crossed.data(), p_);
        for (int i = 0; i < o_; ++i)
        {
            for (int j = 0; j < o_; ++j)
            {
                for (int a = 0; a < v_; ++a)
                {
                    for (int b = 0; b < v_; ++b)
                    {
                        auto& u = u_(i, j, a, b);
                        u += ring(i * v_ + a, j * v_ + b) + ring(j * v_ + b, i * v_ + a) -
                             crossed(i * v_ + b, j * v_ + a) - crossed(j * v_ + a, i * v_ + b);
                        u /= mp_denominator(eps_(i), eps_(j), eps_(o_ + a), eps_(o_ + b));
                    }
                }
            }
        }
    }

    [[nodiscard]] double singles_source(const Tensor& t, int i, int a) const
    {
        double value = 0;
        for (int l = 0; l < o_; ++l)
        {
            for (int d = 0; d < v_; ++d)
            {
                for (int c = 0; c < v_; ++c)
                {
                    value += (2 * t(i, l, c, d) - t(l, i, c, d)) * g_.ovvv(l, d, a, c);
                }
                for (int m = 0; m < o_; ++m)
                {
                    value -= (2 * t(m, l, a, d) - t(l, m, a, d)) * g_.ovoo(l, d, m, i);
                }
            }
        }
        return value;
    }

    void virtual_density(Matrix& delta, Matrix& density, Matrix& virt) const
    {
        for (int i = 0; i < o_; ++i)
        {
            for (int j = 0; j < o_; ++j)
            {
                for (int a = 0; a < v_; ++a)
                {
                    for (int b = 0; b < v_; ++b)
                    {
                        for (int c = 0; c < v_; ++c)
                        {
                            const double h = spin_(i * v_ + a, j * v_ + c);
                            const double hu = 2 * u_(i, j, a, c) - u_(j, i, a, c);
                            density(a, b) += h * t_(i, j, b, c);
                            delta(a, b) -= .5 * ((h + hu) * g_.ovvo(i, b, c, j) + h * ladder_(i, j, b, c));
                            virt(a, b) -= .5 * ((h + hu) * t_(i, j, b, c) + h * u_(i, j, b, c));
                        }
                    }
                }
            }
        }
    }

    [[nodiscard]] double one_particle(int a, int b, const Matrix& s, const Matrix& holes, const Matrix& particles) const
    {
        double val = a == b ? eps_(o_ + a) : 0.;
        for (int i = 0; i < o_; ++i)
        {
            for (int j = 0; j < o_; ++j)
            {
                val -= holes(i, j) * (2 * g_.oovv(i, j, a, b) - g_.ovvo(i, b, a, j));
            }
            for (int d = 0; d < v_; ++d)
            {
                val += s(i, d) * (4 * g_.ovvv(i, d, a, b) - g_.ovvv(i, a, d, b) - g_.ovvv(i, b, d, a));
            }
        }
        for (int c = 0; c < v_; ++c)
        {
            for (int d = 0; d < v_; ++d)
            {
                val += particles(c, d) * (2 * g_.vvvv(a, c, b, d) - g_.vvvv(a, c, d, b));
            }
        }
        return val;
    }

    // Compute w + Hs/2 directly. The energy-weighted terms cancel Hs/2
    // and H times the singles source because (eps_i-eps_a)s_ia=source_ia.
    // This keeps the full third-order transition without subtracting large terms.
    void occupied_singles(Matrix& occupied, const Matrix& s, const Matrix& holes, const Matrix& particles,
                          const Matrix& f, const Matrix& h2) const;
};

void Expansion::occupied_singles(Matrix& occupied, const Matrix& s, const Matrix& holes, const Matrix& particles,
                                 const Matrix& f, const Matrix& h2) const
{
    const int oo = o_ * o_;
    const int vv = v_ * v_;
    const Tensor spin = 2. * t_ - xt::transpose(t_, {1, 0, 2, 3});
    // Reuse the coupling contraction pairs[na,de] = sum_lm (la|mn)t[lm,de].
    // This removes the four-hole density and its O(o^4 v^2) product.
    Matrix hole = xt::zeros<double>({o_, v_});
    for (int n = 0; n < o_; ++n)
    {
        gemm('T', 'N', v_, o_, vv, 1, &pairs_(n * v_, 0), vv, &spin(0, n, 0, 0), o_ * vv, 1, hole.data(), v_);
    }
    Matrix pp = xt::empty<double>({vv, vv});
    gemm('N', 'T', vv, vv, oo, 1, t_.data(), vv, spin.data(), vv, 0, pp.data(), vv);
    for (int i = 0; i < o_; ++i)
    {
        for (int a = 0; a < v_; ++a)
        {
            double val = singles_source(u_, i, a) + hole(i, a);
            for (int l = 0; l < o_; ++l)
            {
                for (int d = 0; d < v_; ++d)
                {
                    val += s(l, d) * (4 * g_.ovvo(i, a, d, l) - g_.ovvo(l, a, d, i) - g_.oovv(l, i, a, d));
                    for (int c = 0; c < v_; ++c)
                    {
                        val += h2(i * v_ + c, l * v_ + d) * g_.ovvv(l, d, c, a) -
                               2 * f(i * v_ + c, l * v_ + d) * g_.ovvv(l, a, c, d);
                    }
                    for (int m = 0; m < o_; ++m)
                    {
                        val += 2 * f(l * v_ + d, m * v_ + a) * g_.ovoo(i, d, l, m) -
                               h2(l * v_ + d, m * v_ + a) * g_.ovoo(l, d, i, m);
                    }
                }
            }
            for (int l = 0; l < o_; ++l)
            {
                for (int m = 0; m < o_; ++m)
                {
                    val -= holes(l, m) * (2 * g_.ovoo(i, a, l, m) - g_.ovoo(l, a, i, m));
                }
            }
            for (int e = 0; e < v_; ++e)
            {
                for (int b = 0; b < v_; ++b)
                {
                    val += particles(e, b) * (2 * g_.ovvv(i, a, e, b) - g_.ovvv(i, b, e, a));
                    for (int d = 0; d < v_; ++d)
                    {
                        val -= pp(e * v_ + b, a * v_ + d) * g_.ovvv(i, e, d, b);
                    }
                }
            }
            occupied(i, a) = -s(i, a) - val / (eps_(i) - eps_(o_ + a));
        }
    }
}
} // namespace

EaAdc3::EaAdc3(const MoBlocks& eri, const Tensor& t, const Energies& eps)
    : g_(eri), o_(static_cast<int>(t.shape(0))), v_(static_cast<int>(t.shape(2))), n_(o_ * v_ * v_),
      a_(xt::empty<double>({v_, v_})), coupling_(xt::empty<double>({n_, v_})),
      occupied_(xt::empty<double>({o_, v_ + n_})), virtual_(xt::eye<double>(v_)), gaps_(v_ + n_), panel_(n_), image_(n_)
{
    const Expansion expansion(g_, t, eps);
    expansion.coupling(coupling_);
    expansion.moments(a_, occupied_, virtual_);
    for (int a = 0; a < v_; ++a)
    {
        gaps_[a] = a_(a, a);
    }
    for (int i = 0; i < o_; ++i)
    {
        for (int a = 0; a < v_; ++a)
        {
            for (int b = 0; b < v_; ++b)
            {
                gaps_[v_ + (i * v_ + a) * v_ + b] = eps(o_ + a) + eps(o_ + b) - eps(i);
            }
        }
    }
}

EaAdc3::Vector EaAdc3::apply(const Vector& x)
{
    const int vv = v_ * v_;
    const int p = o_ * v_;
    Vector y(gaps_.size());
    const double* r = x.data() + v_;
    double* z = y.data() + v_;
    gemm('N', 'N', v_, 1, v_, 1, a_.data(), v_, x.data(), v_, 0, y.data(), v_);
    gemm('N', 'N', v_, 1, n_, 1, coupling_.data(), v_, r, n_, 1, y.data(), v_);
    gemm('T', 'N', n_, 1, v_, 1, coupling_.data(), v_, x.data(), v_, 0, z, n_);
    gemm('T', 'N', vv, o_, vv, 1, g_.vvvv.data(), vv, r, vv, 1, z, vv);
    // V and the sum of exchange interactions commute with S. The direct
    // term becomes S J_y S. Its spectator x is the contiguous panel index.
    for (int i = 0; i < o_; ++i)
    {
        for (int a = 0; a < v_; ++a)
        {
            for (int b = 0; b < v_; ++b)
            {
                const int k = (i * v_ + a) * v_ + b;
                const int l = (i * v_ + b) * v_ + a;
                panel_[k] = ea_metric(r[l], r[k]);
                z[k] += gaps_[v_ + k] * r[k];
            }
        }
    }
    gemm('N', 'N', v_, p, p, 1, panel_.data(), v_, g_.direct.data(), p, 0, image_.data(), v_);
    for (int i = 0; i < o_; ++i)
    {
        for (int a = 0; a < v_; ++a)
        {
            for (int b = 0; b < v_; ++b)
            {
                const int k = (i * v_ + a) * v_ + b;
                const int l = (i * v_ + b) * v_ + a;
                z[k] += ea_metric(image_[l], image_[k]);
                panel_[k] = r[l];
            }
        }
    }
    gemm('N', 'N', v_, p, p, -1, r, v_, g_.exchange.data(), p, 1, z, v_);
    gemm('N', 'N', v_, p, p, -1, panel_.data(), v_, g_.exchange.data(), p, 0, image_.data(), v_);
    for (int i = 0; i < o_; ++i)
    {
        for (int a = 0; a < v_; ++a)
        {
            for (int b = 0; b < v_; ++b)
            {
                z[(i * v_ + a) * v_ + b] += image_[(i * v_ + b) * v_ + a];
            }
        }
    }
    return y;
}

EaAdc3::Vector EaAdc3::strengths(const std::vector<Vector>& roots) const
{
    Matrix panel = xt::empty<double>({roots.size(), gaps_.size()});
    for (std::size_t k = 0; k < roots.size(); ++k)
    {
        std::copy(roots[k].begin(), roots[k].end(), panel.data() + k * gaps_.size());
    }
    auto values = ea_strengths(occupied_, virtual_, panel);
    if (!std::ranges::all_of(values, [](double value) { return std::isfinite(value); }))
    {
        throw std::runtime_error("Nonfinite EA-ADC(3) strength");
    }
    return values;
}
} // namespace ATV::cpu::scf::internal
