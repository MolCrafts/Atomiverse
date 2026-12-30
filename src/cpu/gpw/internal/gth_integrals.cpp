/// @file src/cpu/gpw/internal/gth_integrals.cpp
/// @brief Implementation of analytic GTH matrix elements (see header).
///
/// Core idea (separable Gaussian-product / moment method):
///   Every integrand here is a product of Cartesian Gaussians (centered at the
///   orbital centers and at the pseudopotential center D) times Cartesian
///   monomials. By the Gaussian product theorem the product of N 1D Gaussians
///   exp(-a_k (x-c_k)^2) is a single Gaussian exp(-gamma (x-Q)^2) times a constant
///   prefactor, with gamma = sum a_k and Q = (sum a_k c_k)/gamma. After shifting
///   t = x - Q, the remaining Cartesian monomials become a polynomial in t whose
///   even moments integrate to (m-1)!!/(2 gamma)^{m/2} sqrt(pi/gamma). Because the
///   3D integrand factorizes across x, y, z (after expanding |r-D|^{2k} with the
///   multinomial theorem), the 3D integral is a product of three such 1D moment
///   integrals. This is exact for any angular momentum.

#include "atomiverse/cpu/gpw/internal/gth_integrals.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>
#include <xtensor/containers/xstorage.hpp>

#include "atomiverse/core/real_harmonics.h"

namespace ATV::cpu::gpw
{

namespace
{

constexpr double kPi = std::numbers::pi;

/// One 1D Gaussian factor (x-c)^l exp(-alpha (x-c)^2).
struct G1
{
    int l;
    double alpha;
    double c;
};

double factorial(int n)
{
    double f = 1.0;
    for (int i = 2; i <= n; ++i)
        f *= i;
    return f;
}

/// Double factorial (m)!! with (-1)!! = 0!! = 1.
double dfact(int m)
{
    double f = 1.0;
    for (int k = m; k > 1; k -= 2)
        f *= k;
    return f;
}

double shifted_coeff(double d, int l, int k)
{
    if (k == l)
        return 1.0;
    const double binom = factorial(l) / (factorial(k) * factorial(l - k));
    return binom * (l - k == 1 ? d : std::pow(d, l - k));
}

/// int_{-inf}^{inf} t^m exp(-gamma t^2) dt; zero for odd m.
double gauss_moment(int m, double gamma)
{
    if (m % 2 != 0)
        return 0.0;
    return dfact(m - 1) / std::pow(2.0 * gamma, m / 2) * std::sqrt(kPi / gamma);
}

/// One axis of a nonlocal projector overlap.
double integral_1d(const G1& a, const G1& b)
{
    const double gamma = a.alpha + b.alpha;
    const double Q = (a.alpha * a.c + b.alpha * b.c) / gamma;
    const double s = a.alpha * b.alpha * (a.c - b.c) * (a.c - b.c);
    double sum = 0.0;
    for (int m = 0; m <= a.l + b.l; m += 2)
    {
        double coeff = 0.0;
        for (int i = std::max(0, m - b.l); i <= std::min(a.l, m); ++i)
            coeff += shifted_coeff(Q - a.c, a.l, i) * shifted_coeff(Q - b.c, b.l, m - i);
        sum += coeff * gauss_moment(m, gamma);
    }
    return std::exp(-s / gamma) * sum;
}

/// Expand |r-D|^{2k} by the multinomial theorem.
template <class Visit>
void radial_terms(int k, Visit visit)
{
    for (int p = 0; p <= k; ++p)
    {
        for (int q = 0; q <= k - p; ++q)
        {
            const int r = k - p - q;
            visit(p, q, r, factorial(k) / (factorial(p) * factorial(q) * factorial(r)));
        }
    }
}

template <class AxisMoment>
double moment3d(int k, AxisMoment axis)
{
    double total = 0.0;
    radial_terms(k, [&](int p, int q, int r, double mult) { total += mult * (axis(0, p) * axis(1, q) * axis(2, r)); });
    return total;
}

/// GTH radial normalization N_i^l = sqrt(2) / (r_l^{l+(4i-1)/2} sqrt(Gamma(l+(4i-1)/2))).
double gth_norm(int l, int iproj, double r_l)
{
    const double e = l + (4.0 * iproj - 1.0) / 2.0;
    return std::numbers::sqrt2 / (std::pow(r_l, e) * std::sqrt(std::tgamma(e)));
}

/// Cached L2(S^2)-normalized real spherical harmonics (r^l Y_lm) for any l.
/// Indexed [l][m]; m in [0, 2l]. Built once (thread-safe static init).
const std::vector<std::vector<RealHarmonic>>& normalized_harmonics()
{
    static const std::vector<std::vector<RealHarmonic>> H = [] {
        std::vector<std::vector<RealHarmonic>> t;
        t.reserve(GthNonlocalChannel::kMaxL + 1);
        for (int l = 0; l <= GthNonlocalChannel::kMaxL; ++l)
            t.push_back(real_spherical_harmonics_normalized(l));
        return t;
    }();
    return H;
}

// M[j] integrates t^j times the factors already applied, t=x-Q.
// Multiplication by (x-C) replaces M[j] by M[j+1] + (Q-C) M[j].
void local_moments(int la, int lb, double qa, double qb, double qd, double variance, double norm,
                   std::span<double> axis)
{
    std::size_t degree = la + lb + 2 * (axis.size() - 1);
    xt::svector<double, 16> moments(degree + 1, 0.0);
    moments[0] = norm;
    for (std::size_t j = 2; j <= degree; j += 2)
        moments[j] = (j - 1) * variance * moments[j - 2];
    const auto multiply = [&](double shift) {
        for (std::size_t j = 0; j < degree; ++j)
            moments[j] = moments[j + 1] + shift * moments[j];
        --degree;
    };
    for (int i = 0; i < la; ++i)
        multiply(qa);
    for (int i = 0; i < lb; ++i)
        multiply(qb);
    axis[0] = moments[0];
    for (std::size_t k = 1; k < axis.size(); ++k)
    {
        multiply(qd);
        multiply(qd);
        axis[k] = moments[0];
    }
}

/// The three Gaussian factors share one product center and prefactor
/// for every pair of Cartesian powers in a shell pair.
template <class Fill>
double local_product(const Prim& a, const Prim& b, const double pp_center[3], double rloc, Fill fill)
{
    const double beta = 1.0 / (2.0 * rloc * rloc);
    const double gamma = a.alpha + b.alpha + beta;
    const double variance = 0.5 / gamma;
    const double norm = std::sqrt(kPi / gamma);
    double separation = 0.0;

    for (int d = 0; d < 3; ++d)
    {
        const double A = a.center[d];
        const double B = b.center[d];
        const double D = pp_center[d];
        const double Q = (a.alpha * A + b.alpha * B + beta * D) / gamma;
        separation += a.alpha * b.alpha * (A - B) * (A - B) + a.alpha * beta * (A - D) * (A - D) +
                      b.alpha * beta * (B - D) * (B - D);

        fill(d, Q - A, Q - B, Q - D, variance, norm);
    }

    return std::exp(-separation / gamma);
}

/// Local moments indexed by the two powers on one Cartesian axis.
/// Each additional angular pair needs only three lookups per radial term.
class LocalAxis
{
    int first_a = 0;
    int first_b = 0;
    int width = 0;
    std::size_t terms = 0;
    xt::svector<double, 64> table;

    [[nodiscard]] std::size_t index(int a, int b) const { return ((a - first_a) * width + b - first_b) * terms; }

  public:
    [[nodiscard]] const double* row(int a, int b) const { return table.data() + index(a, b); }

    void fill(std::span<const Prim> bra, std::span<const Prim> ket, int d, double qa, double qb, double qd,
              double variance, double norm, std::size_t count)
    {
        const auto power = [d](const Prim& p) { return p.l[d]; };
        const auto a = std::ranges::minmax_element(bra, {}, power);
        const auto b = std::ranges::minmax_element(ket, {}, power);
        first_a = power(*a.min);
        first_b = power(*b.min);
        width = power(*b.max) - first_b + 1;
        terms = count;
        table.resize(terms * width * (power(*a.max) - first_a + 1));
        for (int i = first_a; i <= power(*a.max); ++i)
        {
            for (int j = first_b; j <= power(*b.max); ++j)
                local_moments(i, j, qa, qb, qd, variance, norm, {table.data() + index(i, j), terms});
        }
    }
};
} // namespace

void gth_local_sr_block(std::span<const Prim> bra, std::span<const Prim> ket, const double pp_center[3], double rloc,
                        const std::vector<double>& c, std::span<double> values)
{
    if (values.size() != bra.size() * ket.size())
        throw std::invalid_argument("GTH local shell pair: incorrect integral block size");
    if (values.empty() || c.empty())
    {
        std::ranges::fill(values, 0.0);
        return;
    }
    LocalAxis axes[3];
    const double factor = local_product(bra.front(), ket.front(), pp_center, rloc,
                                        [&](int d, double qa, double qb, double qd, double variance, double norm) {
                                            axes[d].fill(bra, ket, d, qa, qb, qd, variance, norm, c.size());
                                        });

    // The radial multinomial depends only on the potential. Expand it
    // once per block, outside the Cartesian pair loop.
    struct Term
    {
        int x, y, z;
        double weight;
    };
    xt::svector<Term, 20> terms;
    for (std::size_t i = 0; i < c.size(); ++i)
    {
        const int k = static_cast<int>(i);
        const double coeff = c[i] / std::pow(rloc, 2 * k);
        radial_terms(k, [&](int x, int y, int z, double mult) { terms.push_back({x, y, z, coeff * mult}); });
    }
    std::size_t pos = 0;
    for (const auto& u : bra)
    {
        for (const auto& v : ket)
        {
            const double* x = axes[0].row(u.l[0], v.l[0]);
            const double* y = axes[1].row(u.l[1], v.l[1]);
            const double* z = axes[2].row(u.l[2], v.l[2]);
            double total = 0;
            for (const auto& term : terms)
                total += term.weight * (x[term.x] * y[term.y] * z[term.z]);
            values[pos++] = factor * total;
        }
    }
}

double gth_local_sr(const Prim& a, const Prim& b, const double pp_center[3], double rloc, const std::vector<double>& c)
{
    if (c.empty())
        return 0.0;
    xt::svector<double, 4> axes[3];
    const double factor =
        local_product(a, b, pp_center, rloc, [&](int d, double qa, double qb, double qd, double variance, double norm) {
            axes[d].resize(c.size());
            local_moments(a.l[d], b.l[d], qa, qb, qd, variance, norm, axes[d]);
        });

    double total = 0.0;
    for (std::size_t i = 0; i < c.size(); ++i)
    {
        const int k = static_cast<int>(i);
        const double coeff = c[i] / std::pow(rloc, 2 * k);
        total += coeff * moment3d(k, [&](int d, int power) { return axes[d][power]; });
    }
    return factor * total;
}

double gth_projector_overlap(const Prim& g, const double pp_center[3], int l, int iproj, double r_l, int m)
{
    const double beta = 1.0 / (2.0 * r_l * r_l);
    const int k = iproj - 1; // radial power r^{2(i-1)} (times r^l from angular part)
    const double N = gth_norm(l, iproj, r_l);
    // r^l Y_lm as a normalized Cartesian polynomial (Use B); the degree-l monomials
    // are the "extra" D-centered powers, the radial r^{2(i-1)} comes from k. Sum
    // moment3d over the polynomial terms — exact for any l.
    const auto& harm = normalized_harmonics()[static_cast<std::size_t>(l)][static_cast<std::size_t>(m)];
    double total = 0.0;
    for (const auto& t : harm)
    {
        const int extra[3] = {t.lx, t.ly, t.lz};
        total += t.coeff * moment3d(k, [&](int d, int power) {
                     return integral_1d({g.l[d], g.alpha, g.center[d]}, {2 * power + extra[d], beta, pp_center[d]});
                 });
    }
    return N * total;
}

double gth_nonlocal(const Prim& a, const Prim& b, const double pp_center[3], const GthNonlocalChannel& ch)
{
    if (ch.nproj == 0)
        return 0.0;
    const int n_m = 2 * ch.l + 1; // all m-components of the l-channel (any l).

    double total = 0.0;
    for (int m = 0; m < n_m; ++m)
    {
        std::vector<double> oa(ch.nproj);
        std::vector<double> ob(ch.nproj);
        for (int i = 0; i < ch.nproj; ++i)
        {
            oa[i] = gth_projector_overlap(a, pp_center, ch.l, i + 1, ch.r, m);
            ob[i] = gth_projector_overlap(b, pp_center, ch.l, i + 1, ch.r, m);
        }
        for (int i = 0; i < ch.nproj; ++i)
        {
            for (int j = 0; j < ch.nproj; ++j)
                total += oa[i] * ch.hij(i, j) * ob[j];
        }
    }
    return total;
}

} // namespace ATV::cpu::gpw
