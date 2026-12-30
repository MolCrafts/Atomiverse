/// @brief Analytic derivatives in a restricted kinetic balance basis.
/// McMurchie and Davidson, J. Comput. Phys. 26, 218 (1978). A real AO pair
/// has five Hermite expansions: LL, and the scalar and three iσ components
/// of (σ·∇a)(σ·∇b)/(4c²). Translating both centers raises the Hermite index.
/// Thus only the derivative on the first center needs its own expansion.
#include "atomiverse/cpu/scf/internal/dhf_gradient.h"
#include "atomiverse/core/gto.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/cpu/scf/internal/dhf_attraction.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/internal/x2c.h"
#include <cmath>
#include <numbers>

namespace ATV::cpu::scf::internal
{
namespace
{
using Z = std::complex<double>;
using Vec = std::array<double, 3>;
using Powers = std::array<int, 3>;
constexpr double scale = .25 / (kLightSpeedAU * kLightSpeedAU);
constexpr double pi = std::numbers::pi;
constexpr int step[] = {1, 10, 100}; // two p pairs, four momenta and a derivative
constexpr Z imag{0, 1};
constexpr Z phase[5][2] = {{1, 1}, {1, 1}, {imag, imag}, {1, -1}, {imag, -imag}};

struct Term
{
    int index;
    double value;
};
struct Channel
{
    std::vector<Term> value;
    std::array<std::vector<Term>, 3> derivative;
};
struct Expansion
{
    Channel channels[5];
    double bound = 0;
};
struct Primitive
{
    double p;
    Vec center;
    double weight;
    std::vector<Expansion> ao;
    double bound = 0;
};
struct Pair
{
    int a, b;
};
struct Block
{
    int order, first, second;
    std::vector<Pair> pairs;
    std::vector<Primitive> primitives;
    double bound = 0;
};

// A displacement or an electronic derivative acts on the original
// primitive, including the power multiplying the lowering term.
template <class Emit>
void displaced(Powers power, int axis, double alpha, Emit emit)
{
    const int l = power[axis];
    ++power[axis];
    emit(power, 2 * alpha);
    if (l)
    {
        power[axis] -= 2;
        emit(power, -l);
    }
}

struct Hermite
{
    double e[3][4][3][7]{};
    Hermite(const native::ShellBlock& a, const native::ShellBlock& b, const Primitive& p)
    {
        for (int d = 0; d < 3; ++d)
        {
            e[d][0][0][0] = 1;
            for (int i = 0; i <= 3; ++i)
            {
                for (int j = 0; j <= 2; ++j)
                {
                    if (i + j == 0)
                        continue;
                    const auto* prev = e[d][i ? i - 1 : 0][i ? j : j - 1];
                    const double delta = p.center[d] - (i ? a : b).center[d];
                    for (int k = 0; k <= i + j; ++k)
                        e[d][i][j][k] = delta * prev[k] + (k ? .5 * prev[k - 1] / p.p : 0) + (k + 1) * prev[k + 1];
                }
            }
        }
    }
    void add(double* out, const Powers& a, const Powers& b, double coefficient) const
    {
        for (int z = 0; z <= a[2] + b[2]; ++z)
        {
            for (int y = 0; y <= a[1] + b[1]; ++y)
            {
                const double yz = coefficient * e[2][a[2]][b[2]][z] * e[1][a[1]][b[1]][y];
                for (int x = 0; x <= a[0] + b[0]; ++x)
                    out[x + 10 * y + 100 * z] += yz * e[0][a[0]][b[0]][x];
            }
        }
    }
    void expand(double (&v)[5][501], Powers a, Powers b, double alpha, double beta, double coefficient) const
    {
        add(v[0], a, b, coefficient);
        for (int x = 0; x < 3; ++x)
        {
            for (int y = 0; y < 3; ++y)
            {
                const int h = x == y ? 1 : 5 - x - y;
                const double sign = x == y || (x + 1) % 3 == y ? scale : -scale;
                displaced(a, x, alpha, [&](Powers i, double u) {
                    displaced(b, y, beta, [&](Powers j, double w) { add(v[h], i, j, coefficient * sign * u * w); });
                });
            }
        }
    }
};

// The triangle inequality applied to the individual Hermite Coulomb
// self-norms bounds each channel and its derivatives, even at a zero of
// the ordinary integral. R_(2t,2u,2v)(0) uses F_(t+u+v)(0)=1/(2L+1).
double compress(const double* values, int order, double p, std::vector<Term>& terms, bool translation)
{
    double bound = 0;
    constexpr double odd[] = {1, 1, 3, 15, 105, 945};
    for (int z = 0; z <= order; ++z)
    {
        for (int y = 0; y <= order - z; ++y)
        {
            for (int x = 0; x <= order - z - y; ++x)
            {
                const int k = x + 10 * y + 100 * z;
                if (values[k] == 0)
                    continue;
                terms.push_back({k, values[k]});
                const int l = x + y + z;
                double norm = std::sqrt(odd[x] * odd[y] * odd[z] * std::pow(p, l) / (2 * l + 1));
                if (translation)
                    norm *= 1 + std::sqrt((2 * l + 1) * p);
                bound += std::abs(values[k]) * norm;
            }
        }
    }
    return bound;
}

Expansion expand(const Hermite& h, const Block& block, const Pair& pair, const IntegralView& ints, double alpha,
                 double beta, bool derivatives)
{
    const auto& a = ints.shells[pair.a];
    const auto& b = ints.shells[pair.b];
    Powers i{};
    Powers j{};
    i[a.cart] = a.l;
    j[b.cart] = b.l;
    Expansion out;
    const bool split = derivatives && block.first != block.second;
    for (int d = -1; d < (split ? 3 : 0); ++d)
    {
        double v[5][501]{};
        if (d < 0)
        {
            h.expand(v, i, j, alpha, beta, 1.);
        }
        else
        {
            displaced(i, d, alpha, [&](Powers shifted, double f) { h.expand(v, shifted, j, alpha, beta, f); });
        }
        for (int k = derivatives ? 0 : 1; k < 5; ++k)
        {
            auto& c = out.channels[k];
            auto& terms = d < 0 ? c.value : c.derivative[d];
            out.bound = std::max(
                out.bound, compress(v[k], block.order + (d >= 0 ? 1 : 0), alpha + beta, terms, d < 0 && derivatives));
        }
    }
    return out;
}

void products(Block& block, const native::ShellBlock& a, const native::ShellBlock& b, const IntegralView& ints,
              bool derivatives)
{
    double r2 = 0;
    for (int d = 0; d < 3; ++d)
    {
        const double dx = a.center[d] - b.center[d];
        r2 += dx * dx;
    }
    for (int i = 0; i < a.n_prim; ++i)
    {
        for (int j = 0; j < b.n_prim; ++j)
        {
            const double alpha = a.alpha[i];
            const double beta = b.alpha[j];
            const double p = alpha + beta;
            const double w = a.coeff[i] * b.coeff[j] * std::exp(-alpha * beta * r2 / p) / p;
            if (w == 0)
                continue;
            Primitive t{p, {}, w, {}};
            for (int d = 0; d < 3; ++d)
                t.center[d] = (alpha * a.center[d] + beta * b.center[d]) / p;
            const Hermite hermite(a, b, t);
            for (const auto& pair : block.pairs)
            {
                const auto& ao = t.ao.emplace_back(expand(hermite, block, pair, ints, alpha, beta, derivatives));
                t.bound = std::max(t.bound, ao.bound);
            }
            t.bound *= std::abs(w) * std::sqrt(2 * pi * pi * std::sqrt(pi / (2 * p)));
            block.bound += t.bound;
            block.primitives.push_back(std::move(t));
        }
    }
}

std::vector<Block> expansion_blocks(const IntegralView& ints, bool derivatives)
{
    std::vector<Block> blocks;
    const auto shells = blocks_from_shells(ints.shells);
    for (const auto& a : shells)
    {
        for (const auto& b : shells)
        {
            if (b.ao_start > a.ao_start)
                break;
            Block block{a.l + b.l + 2, ints.shell_atom[a.ao_start], ints.shell_atom[b.ao_start], {}, {}};
            for (int i = a.ao_start; i < a.ao_start + a.n_cart; ++i)
            {
                for (int j = b.ao_start; j < b.ao_start + b.n_cart && j <= i; ++j)
                    block.pairs.push_back({i, j});
            }
            products(block, a, b, ints, derivatives);
            if (block.bound > 0)
                blocks.push_back(std::move(block));
        }
    }
    return blocks;
}

// In-place R^m recurrence in descending powers. One table serves the
// Cartesian siblings, all Pauli channels and all three displacements.
void coulomb(double* r, int order, const Vec& p, const double* q, double rho, double factor)
{
    Vec delta{};
    double rr = 0;
    for (int i = 0; i < 3; ++i)
    {
        delta[i] = p[i] - q[i];
        rr += delta[i] * delta[i];
    }
    double f[10];
    boys_sequence(order, rho * rr, f);
    for (int i = 0; i <= order; ++i)
    {
        f[i] *= factor;
        factor *= -2 * rho;
    }
    r[0] = f[order];
    for (int m = order - 1; m >= 0; --m)
    {
        for (int z = order - m; z >= 0; --z)
        {
            for (int y = order - m - z; y >= 0; --y)
            {
                for (int x = order - m - z - y; x > 0; --x)
                {
                    const int k = x + 10 * y + 100 * z;
                    r[k] = delta[0] * r[k - 1] + (x > 1 ? (x - 1) * r[k - 2] : 0.);
                }
                const int k = 10 * y + 100 * z;
                if (y)
                {
                    r[k] = delta[1] * r[k - 10] + (y > 1 ? (y - 1) * r[k - 20] : 0.);
                }
                else if (z)
                {
                    r[k] = delta[2] * r[k - 100] + (z > 1 ? (z - 1) * r[k - 200] : 0.);
                }
            }
        }
        r[0] = f[m];
    }
}

template <class Visit>
void quartets(const Block& a, const Block& b, int extra, Visit visit)
{
    for (const auto& u : a.primitives)
    {
        if (u.bound * b.bound < 1e-18)
            continue;
        for (const auto& v : b.primitives)
        {
            if (u.bound * v.bound < 1e-19)
                continue;
            const double sum = u.p + v.p;
            double r[901];
            coulomb(r, a.order + b.order + extra, u.center, v.center.data(), u.p * v.p / sum,
                    2 * pi * pi * std::sqrt(pi / sum) * u.weight * v.weight);
            for (std::size_t i = 0; i < u.ao.size(); ++i)
            {
                for (std::size_t j = 0; j < v.ao.size() && (&a != &b || j <= i); ++j)
                    visit(i, j, u.ao[i], v.ao[j], r);
            }
        }
    }
}

template <class Visit>
void orientations(Pair a, Pair b, Visit visit)
{
    // Electron interchange leaves the scalar energy invariant.
    for (int x = 0; x <= (a.a != a.b); ++x)
    {
        for (int y = 0; y <= (b.a != b.b); ++y)
            visit(x ? a.b : a.a, x ? a.a : a.b, y ? b.b : b.a, y ? b.a : b.b, x, y);
    }
}

int spin(int h, int s) { return h == 2 || h == 3 ? 1 - s : s; }
double parity(int index) { return ((index + index / 10 + index / 100) % 2) ? -1. : 1.; }

using Weights = std::array<std::array<double, 5>, 5>;
Weights weights(Pair a, Pair b, const ComplexMatrix& p, int n)
{
    Weights w{};
    const double count = (a.a == b.a && a.b == b.b) ? .5 : 1.;
    orientations(a, b, [&](int i, int j, int k, int l, int x, int y) {
        for (int h = 0; h < 5; ++h)
        {
            for (int g = 0; g < 5; ++g)
            {
                Z sum{};
                for (int s = 0; s < 2; ++s)
                {
                    const int u = i + n * (2 * (h != 0) + s);
                    const int v = j + n * (2 * (h != 0) + spin(h, s));
                    for (int t = 0; t < 2; ++t)
                    {
                        const int r = k + n * (2 * (g != 0) + t);
                        const int q = l + n * (2 * (g != 0) + spin(g, t));
                        sum += phase[h][s] * phase[g][t] * (p(v, u) * p(q, r) - p(q, u) * p(v, r));
                    }
                }
                w[h][g] += ((x && h >= 2) != (y && g >= 2) ? -count : count) * sum.real();
            }
        }
    });
    return w;
}

// d(A+B) differentiates R. dA and dC act on the original primitive
// before applying kinetic balance. dB and dD follow by translation.
struct Derivatives
{
    Vec first{}, third{}, translation{};
    void add(const Channel& a, const Channel& b, const double* r, double w)
    {
        for (const auto& v : b.value)
        {
            const double f = w * parity(v.index) * v.value;
            for (const auto& u : a.value)
            {
                const double g = f * u.value;
                for (int d = 0; d < 3; ++d)
                    translation[d] += g * r[u.index + v.index + step[d]];
            }
            for (int d = 0; d < 3; ++d)
            {
                for (const auto& u : a.derivative[d])
                    first[d] += f * u.value * r[u.index + v.index];
            }
        }
        for (int d = 0; d < 3; ++d)
        {
            for (const auto& v : b.derivative[d])
            {
                const double f = w * parity(v.index) * v.value;
                for (const auto& u : a.value)
                    third[d] += f * u.value * r[u.index + v.index];
            }
        }
    }
    void scatter(RealMatrix& grad, const Block& a, int c, int d) const
    {
        for (int t = 0; t < 3; ++t)
        {
            grad(a.first, t) += first[t];
            grad(a.second, t) += translation[t] - first[t];
            grad(c, t) += third[t];
            grad(d, t) -= translation[t] + third[t];
        }
    }
};

void two_body(RealMatrix& grad, const Block& a, const Block& b, const ComplexMatrix& density, int n)
{
    if (a.first == a.second && a.first == b.first && a.first == b.second)
        return;
    Weights w[9][9];
    for (std::size_t i = 0; i < a.pairs.size(); ++i)
    {
        for (std::size_t j = 0; j < b.pairs.size() && (&a != &b || j <= i); ++j)
            w[i][j] = weights(a.pairs[i], b.pairs[j], density, n);
    }
    Derivatives result;
    quartets(a, b, 1, [&](std::size_t i, std::size_t j, const Expansion& u, const Expansion& v, const double* r) {
        for (int h = 0; h < 5; ++h)
        {
            for (int k = 0; k < 5; ++k)
            {
                if (w[i][j][h][k] != 0.)
                    result.add(u.channels[h], v.channels[k], r, w[i][j][h][k]);
            }
        }
    });
    result.scatter(grad, a, b.first, b.second);
}

// The nucleus is a point ket. The same raised R table differentiates
// σ·p V σ·p including the moving Coulomb center and all cross terms.
void attraction(RealMatrix& grad, const Block& block, const IntegralView& ints, const ComplexMatrix& p)
{
    const int n = ints.n_ao_cart();
    double w[9][5]{};
    for (std::size_t i = 0; i < block.pairs.size(); ++i)
    {
        const auto [a, b] = block.pairs[i];
        for (int h = 1; h < 5; ++h)
        {
            for (int s = 0; s < 2; ++s)
                w[i][h] += (a == b ? 1. : 2.) * (phase[h][s] * p(b + n * (2 + spin(h, s)), a + n * (2 + s))).real();
        }
    }
    for (int c = 0; c < static_cast<int>(ints.atoms.size()); ++c)
    {
        const auto& atom = ints.atoms[c];
        Derivatives result;
        for (const auto& u : block.primitives)
        {
            double r[501];
            coulomb(r, block.order + 1, u.center, atom.pos, u.p, -2 * pi * atom.Z * u.weight);
            for (std::size_t i = 0; i < u.ao.size(); ++i)
            {
                for (int h = 1; h < 5; ++h)
                {
                    const auto& channel = u.ao[i].channels[h];
                    for (int d = 0; d < 3; ++d)
                    {
                        for (const auto& t : channel.value)
                            result.translation[d] += w[i][h] * t.value * r[t.index + step[d]];
                        for (const auto& t : channel.derivative[d])
                            result.first[d] += w[i][h] * t.value * r[t.index];
                    }
                }
            }
        }
        result.scatter(grad, block, c, c);
    }
}

// Contract both kinetic-balance pairs without a spinor ERI tensor.
void small_integrals(double (&g)[4][4], const Expansion& u, const Expansion& v, const double* r)
{
    for (int k = 1; k < 5; ++k)
    {
        for (const auto& t : v.channels[k].value)
        {
            const double f = parity(t.index) * t.value;
            for (int h = 1; h < 5; ++h)
            {
                for (const auto& s : u.channels[h].value)
                    g[h - 1][k - 1] += f * s.value * r[s.index + t.index];
            }
        }
    }
}

ComplexMatrix rotate(const ComplexMatrix& u, const ComplexMatrix& p)
{
    const int n = static_cast<int>(u.shape(0));
    auto transform = zeros(2 * n, 2 * n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            transform(i, j) = transform(n + i, n + j) = u(i, j);
    }
    return linalg::c_mul(linalg::c_mul(transform, p), adjoint(transform));
}
} // namespace

DhfGradient::DhfGradient(const IntegralView& ints, const ComplexMatrix& density, const ComplexMatrix& weighted)
{
    const IntegralDerivPack deriv(ints);
    nuclear = deriv.dV_nuc;
    core = metric = coulomb_exchange = xt::zeros<double>(nuclear.shape());
    const auto u = dhf_spinors(ints);
    auto p = rotate(u, density);
    const auto q = rotate(u, weighted);
    const int n = ints.n_basis;
    for (int a = 0; a < deriv.n_atoms; ++a)
    {
        for (int d = 0; d < 3; ++d)
        {
            for (int s = 0; s < 2; ++s)
            {
                for (int i = 0; i < n; ++i)
                {
                    for (int j = 0; j < n; ++j)
                    {
                        const int l = i + s * n;
                        const int r = j + s * n;
                        const int x = l + 2 * n;
                        const int y = r + 2 * n;
                        const double dt = deriv.dT(a, d, i, j);
                        core(a, d) += deriv.dV(a, d, i, j) * p(r, l).real() + dt * (p(y, l) + p(r, x) - p(y, x)).real();
                        metric(a, d) += deriv.dS(a, d, i, j) * q(r, l).real() + 2 * scale * dt * q(y, x).real();
                    }
                }
            }
        }
    }
    if (ints.spherical())
        p = rotate(block_diag_real(ints.c2s), p);
    const auto blocks = expansion_blocks(ints, true);
    for (const auto& a : blocks)
    {
        attraction(core, a, ints, p);
        for (const auto& b : blocks)
        {
            if (a.bound * b.bound >= 1e-17)
                two_body(coulomb_exchange, a, b, p, n);
            if (&a == &b)
                break;
        }
    }
}

DhfSmall::DhfSmall(const IntegralView& ints)
{
    const auto blocks = expansion_blocks(ints, false);
    for (const auto& a : blocks)
    {
        for (const auto& b : blocks)
        {
            if (a.bound * b.bound >= 1e-17)
            {
                const auto offset = cache_.size();
                for (std::size_t i = 0; i < a.pairs.size(); ++i)
                {
                    for (std::size_t j = 0; j < b.pairs.size() && (&a != &b || j <= i); ++j)
                        cache_.push_back({a.pairs[i].a, a.pairs[i].b, b.pairs[j].a, b.pairs[j].b});
                }
                quartets(a, b, 0,
                         [&](std::size_t i, std::size_t j, const Expansion& u, const Expansion& v, const double* r) {
                             auto& q = cache_[offset + (&a == &b ? i * (i + 1) / 2 : i * b.pairs.size()) + j];
                             small_integrals(q.g, u, v, r);
                         });
            }
            if (&a == &b)
                break;
        }
    }
}

void DhfSmall::add(const ComplexMatrix& ss, ComplexMatrix& j, ComplexMatrix& k) const
{
    const int n = static_cast<int>(ss.shape(0)) / 2;
    for (const auto& q : cache_)
    {
        const bool distinct = q.a != q.c || q.b != q.d;
        orientations({q.a, q.b}, {q.c, q.d}, [&](int a, int b, int c, int d, int x, int y) {
            for (int h = 1; h < 5; ++h)
            {
                for (int g = 1; g < 5; ++g)
                {
                    double f = q.g[h - 1][g - 1];
                    if (f == 0.)
                        continue;
                    if ((x && h >= 2) != (y && g >= 2))
                        f = -f;
                    for (int s = 0; s < 2; ++s)
                    {
                        const int u = a + s * n;
                        const int v = b + spin(h, s) * n;
                        for (int t = 0; t < 2; ++t)
                        {
                            const int r = c + t * n;
                            const int l = d + spin(g, t) * n;
                            const Z z = f * phase[h][s] * phase[g][t];
                            j(u, v) += z * ss(l, r);
                            k(u, l) += z * ss(v, r);
                            if (distinct)
                            {
                                j(r, l) += z * ss(v, u);
                                k(r, v) += z * ss(l, u);
                            }
                        }
                    }
                }
            }
        });
    }
}
} // namespace ATV::cpu::scf::internal
