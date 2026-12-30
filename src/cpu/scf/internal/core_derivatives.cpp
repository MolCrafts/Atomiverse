/// @file cpu/scf/internal/core_derivatives.cpp
/// @brief Values and center derivatives of one shell pair from shared recurrences.
#include "atomiverse/cpu/scf/internal/core_derivatives.h"
#include "atomiverse/cpu/scf/cart.h"
#include "nuclear_recurrence.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

namespace ATV::cpu::scf::internal
{
namespace
{
constexpr double pi = std::numbers::pi;
using namespace nuclear;
} // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity): a kernel over primitive pairs and nuclei
void core_derivative_pair(const native::ShellBlock& bra, const native::ShellBlock& ket,
                          const std::vector<native::Atom>& nuclei, double* out, double* overlap)
{
    const native::ShellBlock& A = bra;
    const native::ShellBlock& B = ket;
    const int n = A.n_cart * B.n_cart;
    const int components = static_cast<int>(14 + 3 * nuclei.size());
    std::fill_n(out, n * components, 0.);
    if (overlap)
        std::fill_n(overlap, 3 * n, 0.);
    int ac[kMaxNCartOrbital][3];
    int bc[kMaxNCartOrbital][3];
    fill_cart_comps(A.l, ac);
    fill_cart_comps(B.l, bc);
    double rr = 0;
    for (int x = 0; x < 3; ++x)
        rr += (A.center[x] - B.center[x]) * (A.center[x] - B.center[x]);
    Recurrence g; // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path
    // Ket primitives outside, bra primitives inside.
    for (int jp = 0; jp < B.n_prim; ++jp)
    {
        for (int ip = 0; ip < A.n_prim; ++ip)
        {
            const double a = A.alpha[ip];
            const double b = B.alpha[jp];
            const double z = a + b;
            const double fac = A.coeff[ip] * B.coeff[jp] * std::exp(-a * b / z * rr);
            double p[3];
            for (int x = 0; x < 3; ++x)
                p[x] = (a * A.center[x] + b * B.center[x]) / z;
            g.build(B.l + 2, A.l + B.l + 3, p, A.center, B.center, .5 / z,
                    fac * pi * std::sqrt(pi) / (z * std::sqrt(z)));
            for (int ia = 0; ia < A.n_cart; ++ia)
            {
                for (int ib = 0; ib < B.n_cart; ++ib)
                {
                    const int k = ia * B.n_cart + ib;
                    const int* i = ac[ia];
                    const int* j = bc[ib];
                    double v[3];
                    double la[3];
                    double lb[3];
                    double da[3];
                    double db[3];
                    for (int x = 0; x < 3; ++x)
                    {
                        const auto& h = g.g[x];
                        v[x] = h[i[x]][j[x]];
                        la[x] = lapi(h, i[x], j[x], a);
                        lb[x] = lapj(h, i[x], j[x], b);
                        da[x] = di(h, i[x], j[x], a);
                        db[x] = dj(h, i[x], j[x], b);
                    }
                    for (int x = 0; x < 3; ++x)
                    {
                        const int y = (x + 1) % 3;
                        const int w = (x + 2) % 3;
                        if (overlap)
                            overlap[x * n + k] -= da[x] * v[y] * v[w];
                        out[k] += -.5 * lb[x] * v[y] * v[w]; // kinetic 1/2 exactly once
                        out[(2 + x) * n + k] += .5 * (di_lapj(g.g[x], i[x], j[x], a, b) * v[y] * v[w] +
                                                      da[x] * (lb[y] * v[w] + v[y] * lb[w]));
                        out[(5 + x) * n + k] += .5 * (dj_lapi(g.g[x], i[x], j[x], a, b) * v[y] * v[w] +
                                                      db[x] * (la[y] * v[w] + v[y] * la[w]));
                    }
                }
            }
            const int order = A.l + B.l + 1;
            for (std::size_t c = 0; c < nuclei.size(); ++c)
            {
                const auto& C = nuclei[c];
                if (C.Z == 0)
                    continue;
                integrate(B.l + 1, order, z, p, A.center, B.center, C.pos, -C.Z * 2 * pi / z * fac,
                          [&](const Recurrence& root) {
                              for (int ia = 0; ia < A.n_cart; ++ia)
                              {
                                  for (int ib = 0; ib < B.n_cart; ++ib)
                                  {
                                      const int k = ia * B.n_cart + ib;
                                      const int* i = ac[ia];
                                      const int* j = bc[ib];
                                      const auto v = root.moments(i, j);
                                      out[n + k] += v[0] * v[1] * v[2];
                                      for (int t = 0; t < 3; ++t)
                                      {
                                          const int y = (t + 1) % 3;
                                          const int s = (t + 2) % 3;
                                          const double da = di(root.g[t], i[t], j[t], a) * v[y] * v[s];
                                          const double db = dj(root.g[t], i[t], j[t], b) * v[y] * v[s];
                                          out[(8 + t) * n + k] -= da;
                                          out[(11 + t) * n + k] -= db;
                                          // rhf.hcore_generator: -Z*(iprinv+iprinv.T).
                                          // This is the operator derivative, evaluated per root,
                                          // not a translation projection of contracted results.
                                          out[(14 + 3 * c + t) * n + k] += da + db;
                                      }
                                  }
                              }
                          });
            }
        }
    }
}
} // namespace ATV::cpu::scf::internal
