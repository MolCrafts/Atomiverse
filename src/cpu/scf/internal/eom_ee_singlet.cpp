// Stanton & Bartlett, JCP 98, 7029 (1993). Differentiate the restricted
// CCSD residual N(T) - Delta T at fixed orbitals in the direction R.
// Delta = eps_i - eps_a, hence the positive virtual and negative occupied
// diagonals in L. Collecting both derivatives of each quadratic term gives
// the full dressed W blocks (the ground-state residual uses half weights).
#include "atomiverse/cpu/scf/internal/eom_ee_singlet.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include "atomiverse/cpu/scf/internal/eom_ip_ccsd_pack.h"
#include <algorithm>
#include <limits>

namespace ATV::cpu::scf::internal
{
using linalg::internal::gemm;

int EomEeSinglet::dimension(int occupied, int virtuals)
{
    if (occupied < 1 || virtuals < 1)
        throw std::invalid_argument("EOM-EE needs occupied and virtual orbitals");
    const long long pairs = 1LL * occupied * virtuals;
    const long long orbitals = 1LL * occupied + virtuals;
    constexpr int limit = std::numeric_limits<int>::max();
    if (pairs > limit || pairs * (pairs + 3) / 2 > limit || pairs * std::max(occupied, virtuals) > limit ||
        orbitals * orbitals > limit)
        throw std::invalid_argument("EOM-EE singlet space exceeds the matrix index range");
    return static_cast<int>(pairs * (pairs + 3) / 2);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
EomEeSinglet::EomEeSinglet(const Tensor& e, const Matrix& s, const Tensor& doubles, const xt::xtensor<double, 1>& eps)
    : o(static_cast<int>(s.shape()[0])), v(static_cast<int>(s.shape()[1])), p(static_cast<int>(s.size())), t(doubles),
      diagonal(dimension(o, v)), direct({s.size(), s.size()}), exchange(direct.shape()), g(t.shape()),
      r(direct.shape()), crossed(r.shape()), theta(r.shape()), ring(r.shape()), swap_ring(r.shape()), r2(t.shape()),
      half(t.shape())
{
    const size_t O = o;
    const size_t V = v;
    const size_t pairs = O * (O + 1) / 2;
    ladder.resize({pairs, V * V});
    Tensor holes({O, O, O, O});
    particles.resize({V, V, V, V});
    q.resize({O, V, O, O});
    up.resize({O, V, V, V});
    down.resize(up.shape());
    particle_response.resize(up.shape());
    ChargedIntermediates blocks(e, s, t, eps);
    blocks.holes(e, s, t, holes, q);
    // ia >= jb implies i >= j. Retain only those output columns of W(kl,ij),
    // keeping every ordered kl in the contraction.
    hole_rows.resize({O * O, pairs});
    for (size_t kl = 0; kl < O * O; ++kl)
    {
        auto* dest = &hole_rows(kl, 0);
        for (size_t i = 0; i < O; ++i)
            dest = std::copy_n(holes.data() + (kl * O + i) * O, i + 1, dest);
    }
    blocks.particles(e, s, t, particles, up, down, g);
    blocks.complete(e, s);
    loo = std::move(blocks.loo);
    lvv = std::move(blocks.lvv);
    doo.resize(loo.shape());
    dvv.resize(lvv.shape());
    h.resize(blocks.h.shape());
    for (int k = 0; k < o; ++k)
    {
        for (int l = 0; l < o; ++l)
        {
            for (int i = 0; i < o; ++i)
            {
                for (int d = 0; d < v; ++d)
                    h(k, l, i, d) = 2 * blocks.h(k, l, i, d) - blocks.h(l, k, i, d);
            }
        }
        // Remove the Fov terms fused into the 2p1h -> 1p block for
        // the virtual response. They still enter the singles projection.
        for (int c = 0; c < v; ++c)
        {
            for (int d = 0; d < v; ++d)
            {
                for (int a = 0; a < v; ++a)
                {
                    particle_response(k, c, d, a) =
                        up(k, c, d, a) - (a == c ? 2 * blocks.f(k, d) : 0.) + (a == d ? blocks.f(k, c) : 0.);
                }
            }
        }
    }
    // Singles diagonal includes the full particle-hole interaction.
    // For doubles retain the two single gaps and diagonal ladder terms.
    size_t pos = p;
    for (int ia = 0; ia < p; ++ia)
    {
        const int i = ia / v;
        const int a = ia % v;
        for (int jb = 0; jb < p; ++jb)
        {
            const int j = jb / v;
            const int b = jb % v;
            direct(ia, jb) = blocks.a(j, i, a, b);
            exchange(ia, jb) = blocks.b(j, i, a, b);
            if (jb <= ia)
            {
                diagonal[pos++] = lvv(a, a) + lvv(b, b) - loo(i, i) - loo(j, j) + holes(i, j, i, j) +
                                  particles(a, b, a, b) - blocks.b(i, i, a, a) - blocks.b(j, j, b, b) -
                                  blocks.b(i, i, b, b) - blocks.b(j, j, a, a);
            }
        }
        diagonal[ia] = lvv(a, a) - loo(i, i) + 2 * direct(ia, ia) - exchange(ia, ia);
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
EomEeSinglet::Vector EomEeSinglet::apply(const Vector& x)
{
    if (x.size() != diagonal.size())
        throw std::invalid_argument("EOM-EE singlet vector dimension");
    const int oo = o * o;
    const int vv = v * v;
    Vector y(x.size());
    size_t pos = p;
    for (int ia = 0; ia < p; ++ia)
    {
        for (int jb = 0; jb <= ia; ++jb)
        {
            const double z = x[pos++];
            r(ia, jb) = r(jb, ia) = z;
        }
    }
    for (int i = 0; i < o; ++i)
    {
        for (int j = 0; j < o; ++j)
        {
            for (int a = 0; a < v; ++a)
            {
                for (int b = 0; b < v; ++b)
                {
                    const int ia = i * v + a;
                    const int jb = j * v + b;
                    r2(i, j, a, b) = r(ia, jb);
                    crossed(ia, jb) = r(i * v + b, j * v + a);
                    theta(ia, jb) = 2 * r(ia, jb) - crossed(ia, jb);
                }
            }
        }
    }

    // Singles: Lvv R1 - R1 Loo + (2A-B)R1 and the two ways of
    // contracting R2 down to a single. BLAS sees row-major panels transposed.
    gemm('T', 'N', v, o, v, 1, lvv.data(), v, x.data(), v, 0, y.data(), v);
    gemm('N', 'T', v, o, o, -1, x.data(), v, loo.data(), o, 1, y.data(), v);
    gemm('T', 'N', p, 1, p, 2, direct.data(), p, x.data(), p, 1, y.data(), p);
    gemm('T', 'N', p, 1, p, -1, exchange.data(), p, x.data(), p, 1, y.data(), p);
    gemm('N', 'N', v, o, p * v, 1, up.data(), v, r2.data(), p * v, 1, y.data(), v);

    // The disconnected terms are the occupied and virtual responses
    // contracted against T2. G(kl,cd) = 2(kc|ld) - (kd|lc).
    gemm('T', 'N', o, o, p * v, 1, r2.data(), p * v, g.data(), p * v, 0, doo.data(), o);
    gemm('N', 'T', v, v, p * o, -1, g.data(), v, r2.data(), v, 0, dvv.data(), v);
    for (int k = 0; k < o; ++k)
    {
        for (int l = 0; l < o; ++l)
        {
            for (int i = 0; i < o; ++i)
            {
                for (int d = 0; d < v; ++d)
                {
                    const double z = h(k, l, i, d);
                    doo(k, i) += z * x[l * v + d];
                    for (int a = 0; a < v; ++a)
                        y[i * v + a] -= z * r2(k, l, a, d);
                }
            }
        }
        for (int c = 0; c < v; ++c)
        {
            for (int d = 0; d < v; ++d)
            {
                for (int a = 0; a < v; ++a)
                    dvv(a, c) += particle_response(k, c, d, a) * x[k * v + d];
            }
        }
    }

    // The only sixth-order contractions per image: hole and particle
    // ladders in (ij,ab), direct and exchange rings in (ia,jb).
    // Both ladders produce o(o+1)/2 rows. Temporarily pack R(ij,cd) in half
    // for the particle ladder, which leaves the occupied pair unchanged.
    const int pairs = static_cast<int>(ladder.shape()[0]);
    gemm('N', 'T', vv, pairs, oo, 1, r2.data(), vv, hole_rows.data(), pairs, 0, ladder.data(), vv);
    auto* dest = half.data();
    for (int i = 0; i < o; ++i)
        dest = std::copy_n(&r2(i, 0, 0, 0), (i + 1) * vv, dest);
    gemm('T', 'N', vv, pairs, vv, 1, particles.data(), vv, half.data(), vv, 1, ladder.data(), vv);
    gemm('N', 'N', p, p, p, 1, theta.data(), p, direct.data(), p, 0, ring.data(), p);
    gemm('N', 'N', p, p, p, -1, r.data(), p, exchange.data(), p, 1, ring.data(), p);
    gemm('N', 'N', p, p, p, 1, crossed.data(), p, exchange.data(), p, 0, swap_ring.data(), p);

    // One partner of P(ia,jb). Act on hole i and particle b, then
    // add the exchanged partner when writing the lower triangle.
    gemm('T', 'N', p * v, o, v, 1, down.data(), v, x.data(), v, 0, half.data(), p * v);
    gemm('N', 'T', p * v, o, o, -1, r2.data(), p * v, loo.data(), o, 1, half.data(), p * v);
    gemm('N', 'T', p * v, o, o, -1, t.data(), p * v, doo.data(), o, 1, half.data(), p * v);
    gemm('T', 'N', v, p * o, v, 1, lvv.data(), v, r2.data(), v, 1, half.data(), v);
    gemm('T', 'N', v, p * o, v, 1, dvv.data(), v, t.data(), v, 1, half.data(), v);
    // q(k,b,i,j) R(k,a), stored temporarily as (b,i,j,a).
    gemm('N', 'T', v, p * o, o, -1, x.data(), v, q.data(), p * o, 0, r2.data(), v);
    const auto partner = [&](int i, int a, int j, int b) {
        return half(i, j, a, b) + r2.data()[((static_cast<size_t>(b) * o + i) * o + j) * v + a] +
               ring(i * v + a, j * v + b) - swap_ring(i * v + b, j * v + a);
    };
    pos = p;
    for (int ia = 0; ia < p; ++ia)
    {
        const int i = ia / v;
        const int a = ia % v;
        for (int jb = 0; jb <= ia; ++jb)
        {
            const int j = jb / v;
            const int b = jb % v;
            y[pos++] = ladder(i * (i + 1) / 2 + j, a * v + b) + partner(i, a, j, b) + partner(j, b, i, a);
        }
    }
    return y;
}

EOMEECCSDResult EomEeSinglet::solve(int roots)
{
    return charged_davidson<EOMEECCSDResult>(diagonal, roots, [this](const Vector& x) { return apply(x); });
}
} // namespace ATV::cpu::scf::internal
