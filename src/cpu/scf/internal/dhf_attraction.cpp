/// @brief Normalized j-spinors and joint quadrature of V and σ·p V σ·p.
#include "atomiverse/cpu/scf/internal/dhf_attraction.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "nuclear_recurrence.h"
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu::scf::internal
{
namespace
{
using Cplx = std::complex<double>;
using CMat = ComplexMatrix;
void fill_l1(Cplx ua[3][6], Cplx ub[3][6])
{
    const double s3 = std::numbers::inv_sqrt3;
    const double s6 = 1.0 / std::sqrt(6.0);
    const double s2 = 1.0 / std::numbers::sqrt2;
    const double s23 = std::sqrt(2.0 / 3.0);
    const Cplx I{0.0, 1.0};
    const Cplx z{0.0, 0.0};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            ua[i][j] = z;
            ub[i][j] = z;
        }
    }
    ua[0][0] = -s3;
    ua[0][3] = s6;
    ua[0][5] = -s2;
    ua[1][0] = I * s3;
    ua[1][3] = -I * s6;
    ua[1][5] = -I * s2;
    ua[2][1] = -s3;
    ua[2][4] = s23;
    ub[0][1] = -s3;
    ub[0][2] = s2;
    ub[0][4] = -s6;
    ub[1][1] = -I * s3;
    ub[1][2] = -I * s2;
    ub[1][4] = -I * s6;
    ub[2][0] = s3;
    ub[2][3] = s23;
}

void place_spinor(CMat& u, int n, int row, int col, int l)
{
    if (l == 0)
    {
        u(row, col) = Cplx{0.0, 0.0};
        u(row, col + 1) = Cplx{1.0, 0.0};
        u(n + row, col) = Cplx{1.0, 0.0};
        u(n + row, col + 1) = Cplx{0.0, 0.0};
        return;
    }
    Cplx ua[3][6];
    Cplx ub[3][6];
    fill_l1(ua, ub);
    for (int i = 0; i < 3; ++i)
    {
        for (int k = 0; k < 6; ++k)
        {
            u(row + i, col + k) = ua[i][k];
            u(n + row + i, col + k) = ub[i][k];
        }
    }
}

// One scalar and one Pauli quaternion per Cartesian pair. The z recurrence
// carries the prefactor, so each product must use each axis exactly once.
struct Attraction
{
    double v = 0, s = 0;
    std::array<double, 3> cross{};
    void add(const nuclear::Recurrence& root, const int* i, const int* j, double a, double b)
    {
        const auto m = root.moments(i, j);
        v += m[0] * m[1] * m[2];
        for (int t = 0; t < 3; ++t)
        {
            const int x = (t + 1) % 3;
            const int y = (t + 2) % 3;
            s += nuclear::didj(root.g[t], i[t], j[t], a, b) * m[x] * m[y];
            cross[t] += m[t] * (nuclear::di(root.g[x], i[x], j[x], a) * nuclear::dj(root.g[y], i[y], j[y], b) -
                                nuclear::di(root.g[y], i[y], j[y], a) * nuclear::dj(root.g[x], i[x], j[x], b));
        }
    }
};

void integrate_pair(const native::ShellBlock& a, const native::ShellBlock& b, const std::vector<native::Atom>& atoms,
                    const std::map<int, double>& exponents, Attraction* out)
{
    int ia[kMaxNCart][3];
    int ib[kMaxNCart][3];
    fill_cart_comps(a.l, ia);
    fill_cart_comps(b.l, ib);
    double r2 = 0;
    for (int t = 0; t < 3; ++t)
    {
        const double d = a.center[t] - b.center[t];
        r2 += d * d;
    }
    for (int p = 0; p < a.n_prim; ++p)
    {
        for (int q = 0; q < b.n_prim; ++q)
        {
            const double aa = a.alpha[p];
            const double bb = b.alpha[q];
            const double gamma = aa + bb;
            const double weight =
                -2 * std::numbers::pi / gamma * a.coeff[p] * b.coeff[q] * std::exp(-aa * bb / gamma * r2);
            double center[3];
            for (int t = 0; t < 3; ++t)
                center[t] = (aa * a.center[t] + bb * b.center[t]) / gamma;
            const auto consume = [&](const nuclear::Recurrence& root) {
                for (int i = 0; i < a.n_cart; ++i)
                {
                    for (int j = 0; j < b.n_cart; ++j)
                        out[i * b.n_cart + j].add(root, ia[i], ib[j], aa, bb);
                }
            };
            for (const auto& atom : atoms)
            {
                // erf(sqrt(zeta) r)/r truncates the Coulomb integral. With
                // t = u/sqrt(gamma+u²), t² <= theta, giving moments
                // theta^(m+1/2) F_m(gamma theta |P-C|²). Keep gamma in the variance.
                const auto found = exponents.find(atom.Z);
                const double theta = found == exponents.end() ? 1. : found->second / (gamma + found->second);
                nuclear::integrate(b.l + 1, a.l + b.l + 2, gamma, center, a.center, b.center, atom.pos,
                                   weight * atom.Z * std::sqrt(theta), consume, theta);
            }
        }
    }
}
} // namespace

ComplexMatrix dhf_spinors(const IntegralView& ints)
{
    if (ints.has_ecp || !ints.ecp_centers.empty())
        throw std::invalid_argument("DHF requires an all-electron basis");
    const int n = ints.n_basis;
    auto u = zeros(2 * n, 2 * n);
    for (const auto& block : blocks_from_shells(ints.shells))
    {
        if (block.l > 1)
            throw std::runtime_error("DHF requires s or p shells (missing kernel dhf_ao_lgt1)");
        place_spinor(u, n, block.ao_start, 2 * block.ao_start, block.l);
    }
    // Rounded contraction coefficients need a final normalization. Spherical
    // columns already contain it. Use this same map for every operator and density.
    if (!ints.spherical())
    {
        for (int i = 0; i < 2 * n; ++i)
        {
            const double scale = 1 / std::sqrt(ints.S(i % n, i % n));
            for (int j = 0; j < 2 * n; ++j)
                u(i, j) *= scale;
        }
    }
    return u;
}

std::pair<ComplexMatrix, ComplexMatrix> dhf_attraction(const IntegralView& ints, const ComplexMatrix& u,
                                                       const std::map<int, double>& exponents)
{
    const int n = ints.n_ao_cart();
    RealMatrix v = xt::zeros<double>({n, n});
    Spnucsp w{v, v, v, v};
    const auto blocks = blocks_from_shells(ints.shells);
    for (const auto& a : blocks)
    {
        for (const auto& b : blocks)
        {
            if (b.ao_start > a.ao_start)
                break;
            Attraction pair[9]{};
            integrate_pair(a, b, ints.atoms, exponents, pair);
            for (int i = 0; i < a.n_cart; ++i)
            {
                for (int j = 0; j < b.n_cart; ++j)
                {
                    const auto& val = pair[i * b.n_cart + j];
                    const int r = a.ao_start + i;
                    const int c = b.ao_start + j;
                    v(r, c) = v(c, r) = val.v;
                    w.s(r, c) = w.s(c, r) = val.s;
                    w.x(r, c) = val.cross[0];
                    w.x(c, r) = -val.cross[0];
                    w.y(r, c) = val.cross[1];
                    w.y(c, r) = -val.cross[1];
                    w.z(r, c) = val.cross[2];
                    w.z(c, r) = -val.cross[2];
                }
            }
        }
    }
    if (ints.spherical())
    {
        for (auto* m : {&v, &w.x, &w.y, &w.z, &w.s})
            *m = sandwich(*m, ints.c2s);
    }
    auto transform = [&](const ComplexMatrix& m) {
        auto result = linalg::c_dagger_mul(u, linalg::c_mul(m, u));
        hermitize(result);
        return result;
    };
    return {transform(block_diag_real(v)), transform(sigma_dot(w.x, w.y, w.z, w.s))};
}
} // namespace ATV::cpu::scf::internal
