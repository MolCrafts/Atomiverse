/// @file cpu/scf/internal/cart2sph.cpp
/// @brief CartToSph tables — common-convention constants + engine-convention
///        double-factorial rescale. @see cart2sph.h for the conventions.

#include "atomiverse/cpu/scf/internal/cart2sph.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/real_harmonics.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"

namespace ATV::cpu::scf::internal
{

namespace
{

/// (2n-1)!! with (-1)!! = 1.
double dfact(int n)
{
    double r = 1.0;
    for (int k = 2 * n - 1; k > 1; k -= 2)
        r *= k;
    return r;
}

} // namespace

CartToSph::CartToSph()
{
    // l = 0, 1: identities.
    matrix_[0] = xt::xtensor<double, 2>({1, 1});
    matrix_[0](0, 0) = 1.0;
    matrix_[1] = xt::zeros<double>({static_cast<std::size_t>(3), static_cast<std::size_t>(3)});
    for (int i = 0; i < 3; ++i)
        matrix_[1](i, i) = 1.0;

    // l = 2 — rows xx,xy,xz,yy,yz,zz; cols m = -2..+2. Constants are the
    // real-Y_2m Cartesian coefficients (pinned at 1e-12 in test_cart2sph.cpp):
    // a = (1/4)sqrt(5/pi) etc., written out digit-exact.
    static const double kD[6][5] = {
        {0.0, 0.0, -0.31539156525252005, 0.0, 0.5462742152960396},
        {1.0925484305920792, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 1.0925484305920792, 0.0},
        {0.0, 0.0, -0.31539156525252005, 0.0, -0.5462742152960396},
        {0.0, 1.0925484305920792, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.6307831305050401, 0.0, 0.0},
    };
    matrix_[2] = xt::zeros<double>({static_cast<std::size_t>(6), static_cast<std::size_t>(5)});
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 5; ++j)
            matrix_[2](i, j) = kD[i][j];
    }

    // l = 3 — rows xxx,xxy,xxz,xyy,xyz,xzz,yyy,yyz,yzz,zzz; cols m = -3..+3.
    static const double kF[10][7] = {
        {0.0, 0.0, 0.0, 0.0, -0.4570457994644657, 0.0, 0.5900435899266435},
        {1.7701307697799304, 0.0, -0.4570457994644657, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, -1.1195289977703462, 0.0, 1.4453057213202771, 0.0},
        {0.0, 0.0, 0.0, 0.0, -0.4570457994644657, 0.0, -1.7701307697799304},
        {0.0, 2.8906114426405543, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 1.8281831978578629, 0.0, 0.0},
        {-0.5900435899266435, 0.0, -0.4570457994644657, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, -1.1195289977703462, 0.0, -1.4453057213202771, 0.0},
        {0.0, 0.0, 1.8281831978578629, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.7463526651802308, 0.0, 0.0, 0.0},
    };
    matrix_[3] = xt::zeros<double>({static_cast<std::size_t>(10), static_cast<std::size_t>(7)});
    for (int i = 0; i < 10; ++i)
    {
        for (int j = 0; j < 7; ++j)
            matrix_[3](i, j) = kF[i][j];
    }

    // l = 4 — rows xxxx,xxxy,xxxz,xxyy,xxyz,xxzz,xyyy,xyyz,xyzz,xzzz,
    //              yyyy,yyyz,yyzz,yzzz,zzzz; cols m = -4..+4. Digit-exact
    // Exercised end-to-end by tests/cpu/scf/internal/test_density_fitting.cpp. g shells
    // also occur in def2-TZVPPD orbital bases.
    static const double kG[15][9] = {
        {0.0, 0.0, 0.0, 0.0, 0.31735664074561293, 0.0, -0.47308734787878, 0.0, 0.6258357354491761},
        {2.5033429417967046, 0.0, -0.94617469575756, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, -2.0071396306718676, 0.0, 1.7701307697799304, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.6347132814912259, 0.0, 0.0, 0.0, -3.755014412695057},
        {0.0, 5.310392309339791, 0.0, -2.0071396306718676, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, -2.5388531259649034, 0.0, 2.8385240872726802, 0.0, 0.0},
        {-2.5033429417967046, 0.0, -0.94617469575756, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, -2.0071396306718676, 0.0, -5.310392309339791, 0.0},
        {0.0, 0.0, 5.6770481745453605, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 2.676186174229157, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.31735664074561293, 0.0, 0.47308734787878, 0.0, 0.6258357354491761},
        {0.0, -1.7701307697799304, 0.0, -2.0071396306718676, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, -2.5388531259649034, 0.0, -2.8385240872726802, 0.0, 0.0},
        {0.0, 0.0, 0.0, 2.676186174229157, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.8462843753216345, 0.0, 0.0, 0.0, 0.0},
    };
    matrix_[4] = xt::zeros<double>({static_cast<std::size_t>(15), static_cast<std::size_t>(9)});
    for (int i = 0; i < 15; ++i)
    {
        for (int j = 0; j < 9; ++j)
            matrix_[4](i, j) = kG[i][j];
    }

    // The generator enumerates 0, +1, -1, ... . Match by powers because
    // the order of monomials within each harmonic is independent of AO order.
    for (int l = 5; l <= kMaxL; ++l)
    {
        const auto harmonics = real_spherical_harmonics_normalized(l);
        int powers[kMaxNCart][3];
        fill_cart_comps(l, powers);
        matrix_[l] = xt::zeros<double>({n_cart_of(l), 2 * l + 1});
        for (int m = -l; m <= l; ++m)
        {
            const int source = m > 0 ? 2 * m - 1 : -2 * m;
            for (const auto& term : harmonics[source])
            {
                for (int row = 0; row < n_cart_of(l); ++row)
                {
                    if (powers[row][0] == term.lx && powers[row][1] == term.ly && powers[row][2] == term.lz)
                        matrix_[l](row, l + m) = term.coeff;
                }
            }
        }
    }

    // Engine convention: block(l) = D(l) · matrix(l), with
    // D_i = sqrt(4π (2lx−1)!!(2ly−1)!!(2lz−1)!! / (2l+1)!!) for l ≥ 2
    // (s/p are unit-normalized in both conventions ⇒ D = 1).
    const double kFourPi = 4.0 * units::pi;
    for (int l = 0; l <= kMaxL; ++l)
    {
        block_[l] = matrix_[l];
        if (l < 2)
            continue;
        int row = 0;
        // Cartesian component order matches cart.h / native integrals:
        // lx descending, then ly descending (xx,xy,xz,yy,yz,zz for d).
        for (int lx = l; lx >= 0; --lx)
        {
            for (int ly = l - lx; ly >= 0; --ly)
            {
                const int lz = l - lx - ly;
                const double denom = dfact(l + 1); // (2l+1)!!
                const double scale = std::sqrt(kFourPi * dfact(lx) * dfact(ly) * dfact(lz) / denom);
                for (std::size_t j = 0; j < block_[l].shape(1); ++j)
                    block_[l](row, j) *= scale;
                ++row;
            }
        }
    }
}

const xt::xtensor<double, 2>& CartToSph::matrix(int l) const
{
    if (l < 0 || l > kMaxL)
    {
        throw std::out_of_range("CartToSph::matrix: l=" + std::to_string(l) + " outside supported range 0.." +
                                std::to_string(kMaxL));
    }
    return matrix_[l];
}

const xt::xtensor<double, 2>& CartToSph::block(int l) const
{
    if (l < 0 || l > kMaxL)
    {
        throw std::out_of_range("CartToSph::block: l=" + std::to_string(l) + " outside supported range 0.." +
                                std::to_string(kMaxL));
    }
    return block_[l];
}

} // namespace ATV::cpu::scf::internal
