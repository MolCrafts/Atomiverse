/// @file src/cpu/semiempirical/xtb_multipoles.h
/// @brief Contracted Gaussian multipoles through real d shells.
#pragma once
#include "xtb_basis.h"
#include "xtb_d_overlap.h"
#include <array>
#include <cmath>
#include <numbers>
#include <ranges>

namespace ATV::cpu::semiempirical::internal
{
inline constexpr double kMultipoleCutoff = 25.0;

struct Gfn2Shell
{
    int atom = 0;
    int l = 0;
    int n_prim = 0;
    int ao0 = 0;
    int partner_begin = 0;
    int partner_end = 0;
    double zeta = 0;
    double alpha[4]{};
    double coeff[4]{};
    double min_alpha = 0;

    // The most diffuse pair minimizes ab/(a+b). Keep the s/p underflow
    // bound (1075 ln 2 < 746) and screen d blocks like their primitives.
    static constexpr double cutoff(int la, int lb) { return la == 2 || lb == 2 ? kMultipoleCutoff : 746.; }

    [[nodiscard]] bool vanishes_with(const Gfn2Shell& other, double r2) const
    {
        const double limit = cutoff(l, other.l);
        return min_alpha * other.min_alpha * r2 > limit * (min_alpha + other.min_alpha);
    }
};

// For each axis integrate (x-A)^i (x-B)^j x^k against the normalized
// Gaussian product. Integration by parts gives <(x-P) f> = <f'>/(2g).
// One extra bra power gives the derivative 2a I(i+1) - i I(i-1).
struct AxisMoments
{
    double integral[4][3][3];
    double slope[3][3][3];

    template <bool Gradient>
    void evaluate(double a, double b, double A, double B, int la, int lb)
    {
        const double t = 0.5 / (a + b);
        const double p = (a * A + b * B) / (a + b);
        const int top = la + (Gradient ? 1 : 0);
        for (int i = 0; i <= top; ++i)
        {
            for (int j = 0; j <= lb; ++j)
            {
                auto& m = integral[i][j];
                if (j)
                {
                    m[0] = (p - B) * integral[i][j - 1][0] +
                           t * ((i ? i * integral[i - 1][j - 1][0] : 0.) + (j > 1 ? integral[i][0][0] : 0.));
                }
                else if (i)
                {
                    m[0] = (p - A) * integral[i - 1][0][0] + (i > 1 ? t * (i - 1) * integral[i - 2][0][0] : 0.);
                }
                else
                {
                    m[0] = 1.;
                }
                for (int k = 0; k < 2; ++k)
                {
                    m[k + 1] = p * m[k] + t * ((i ? i * integral[i - 1][j][k] : 0.) +
                                               (j ? j * integral[i][j - 1][k] : 0.) + k * m[0]);
                }
            }
        }
        if constexpr (Gradient)
        {
            for (int i = 0; i <= la; ++i)
            {
                for (int j = 0; j <= lb; ++j)
                {
                    for (int k = 0; k < 3; ++k)
                        slope[i][j][k] = 2 * a * integral[i + 1][j][k] - (i ? i * integral[i - 1][j][k] : 0.);
                }
            }
        }
    }
};

// Global moments in the order 1, x,y,z, xx,xy,yy,xz,yz,zz.
// The gradient block stores an additional xyz triple per moment.
template <bool Gradient, bool Quadrupole = true>
struct MultipoleBlock
{
    static constexpr int kOverlap = 0;
    static constexpr int kDipole = kOverlap + 1;
    static constexpr int kQuadrupole = kDipole + 3;
    static constexpr int kMomentCount = kQuadrupole + (Quadrupole ? 6 : 0);

    static constexpr int derivative_offset(int moment) { return kMomentCount + 3 * moment; }

    using Entry = std::array<double, Gradient ? derivative_offset(kMomentCount) : kMomentCount>;
    Entry ao[5][5];

    // The s/p Cartesian functions are already in orbital order. Fixed
    // dimensions let the compiler unroll the axis recurrences and write
    // each contracted moment directly to its destination.
    void contract(const Gfn2Shell& left, const double A[3], const Gfn2Shell& right, const double B[3], double r2)
    {
        if (left.l == 2 || right.l == 2)
        {
            harmonics(left, A, right, B, r2);
        }
        else if (left.l == 0 && right.l == 0)
        {
            cartesian<0, 0>(left, A, right, B, r2, ao);
        }
        else if (left.l == 0)
        {
            cartesian<0, 1>(left, A, right, B, r2, ao);
        }
        else if (right.l == 0)
        {
            cartesian<1, 0>(left, A, right, B, r2, ao);
        }
        else
        {
            cartesian<1, 1>(left, A, right, B, r2, ao);
        }
    }

    void contract(const basis::Shell& left, const double A[3], const basis::Shell& right, const double B[3], double r2)
    {
        harmonics(left, A, right, B, r2);
    }

  private:
    template <int La = -1, int Lb = -1, class Shell>
    static void cartesian(const Shell& left, const double A[3], const Shell& right, const double B[3], double r2,
                          auto& cart)
    {
        const int la = La < 0 ? left.l : La;
        const int lb = Lb < 0 ? right.l : Lb;
        constexpr double limit = La < 0 ? kMultipoleCutoff : Gfn2Shell::cutoff(La, Lb);
        static constexpr int powers[][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {2, 0, 0},
                                            {1, 1, 0}, {0, 2, 0}, {1, 0, 1}, {0, 1, 1}, {0, 0, 2}};
        const int na = (la + 1) * (la + 2) / 2;
        const int nb = (lb + 1) * (lb + 2) / 2;
        for (int i = 0; i < na; ++i)
        {
            for (int j = 0; j < nb; ++j)
                cart[i][j].fill(0.);
        }
        for (const auto& [a, ca] : primitives(left))
        {
            for (const auto& [b, cb] : primitives(right))
            {
                const double exponent = a * b * r2 / (a + b);
                if (exponent > limit)
                    continue;
                const double t = std::numbers::pi / (a + b);
                const double weight = ca * cb * t * std::sqrt(t) * std::exp(-exponent);
                AxisMoments axis[3];
                for (int k = 0; k < 3; ++k)
                    axis[k].evaluate<Gradient>(a, b, A[k], B[k], la, lb);
                for (int i = 0; i < na; ++i)
                {
                    const auto& l = powers[la * la + i];
                    for (int j = 0; j < nb; ++j)
                    {
                        const auto& r = powers[lb * lb + j];
                        Entry& dst = cart[i][j];
                        for (int m = kOverlap; m < kMomentCount; ++m)
                        {
                            const auto& k = powers[m];
                            const double x = axis[0].integral[l[0]][r[0]][k[0]];
                            const double y = axis[1].integral[l[1]][r[1]][k[1]];
                            const double z = axis[2].integral[l[2]][r[2]][k[2]];
                            dst[m] += weight * x * y * z;
                            if constexpr (Gradient)
                            {
                                const int offset = derivative_offset(m);
                                dst[offset] += weight * axis[0].slope[l[0]][r[0]][k[0]] * y * z;
                                dst[offset + 1] += weight * x * axis[1].slope[l[1]][r[1]][k[1]] * z;
                                dst[offset + 2] += weight * x * y * axis[2].slope[l[2]][r[2]][k[2]];
                            }
                        }
                    }
                }
            }
        }
    }

    template <class Shell>
    void harmonics(const Shell& left, const double A[3], const Shell& right, const double B[3], double r2)
    {
        const int la = left.l;
        const int lb = right.l;
        const int nb = (lb + 1) * (lb + 2) / 2;
        Entry cart[6][6];
        cartesian(left, A, right, B, r2, cart);
        // Apply each real harmonic once after contraction. D^T H D/2
        // gives half the diagonal coefficient and the full mixed one.
        Entry tmp[5][6];
        for (int j = 0; j < nb; ++j)
        {
            transform(
                la, [&](int i) -> const Entry& { return cart[i][j]; }, [&](int i) -> Entry& { return tmp[i][j]; });
        }
        for (int i = 0; i < 2 * la + 1; ++i)
            transform(lb, [&](int j) -> const Entry& { return tmp[i][j]; }, [&](int j) -> Entry& { return ao[i][j]; });
    }

    static const auto& primitives(const basis::Shell& sh) { return sh.prim; }
    static auto primitives(const Gfn2Shell& sh)
    {
        return std::views::iota(0, sh.n_prim) |
               std::views::transform([&sh](int i) { return basis::Prim{sh.alpha[i], sh.coeff[i]}; });
    }

    static void transform(int l, auto input, auto output)
    {
        if (l < 2)
        {
            for (int i = 0; i < 2 * l + 1; ++i)
                output(i) = input(i);
            return;
        }
        for (int i = 0; i < 5; ++i)
        {
            auto& result = output(i);
            result.fill(0.);
            const auto& h = SolidHarmonic::hessian[i];
            int c = 0;
            for (int y = 0; y < 3; ++y)
            {
                for (int x = 0; x <= y; ++x, ++c)
                {
                    const double factor = (x == y ? 0.5 : 1.) * h[x][y];
                    if (factor != 0)
                    {
                        for (std::size_t m = 0; m < result.size(); ++m)
                            result[m] += factor * input(c)[m];
                    }
                }
            }
        }
    }
};
} // namespace ATV::cpu::semiempirical::internal
