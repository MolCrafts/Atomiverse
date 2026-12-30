#include "atomiverse/cpu/scf/internal/ucphf_pack.h"
#include <gtest/gtest.h>

using namespace ATV::cpu::scf;

TEST(UCphfPack, SolveSatisfiesCoupledEquationsForBothSolvers)
{
    internal::IntegralWorkspace pack;
    pack.n_basis = 4;
    pack.S = xt::eye<double>(4);
    pack.ERI = xt::zeros<double>({4, 4, 4, 4});
    // One pair product couples alpha (2,0) and beta (2,0).
    for (int i : {0, 2})
    {
        for (int k : {0, 2})
            pack.ERI(i, 2 - i, k, 2 - k) = .04;
    }
    RealVector energies = {-1., -.4, .2, .8};
    SlaterDeterminant det{pack.S, energies, RealVector{1., 1., 0., 0.}, 2,
                          pack.S, energies, RealVector{1., 0., 0., 0.}, 1};
    xt::xtensor<double, 4> ds = xt::zeros<double>({1, 3, 4, 4});
    auto fa = ds;
    auto fb = ds;
    fa(0, 0, 2, 0) = fa(0, 0, 0, 2) = .3;
    fb(0, 1, 2, 0) = fb(0, 1, 0, 2) = .2;
    internal::UCphfPack cp(det, pack, pack.ERI, ds, fa, fb);
    for (int threshold : {0, 256})
    {
        cp.set_dense_threshold(threshold);
        cp.solve();
        EXPECT_EQ(cp.iterations(), threshold ? 0 : 2);
        for (int x = 0; x < 3; ++x)
        {
            RealVector u = xt::zeros<double>({7});
            for (int p = 0; p < 7; ++p)
                u(p) = cp.response()(x, p);
            const auto y = cp.apply_lhs(u);
            for (int p = 0; p < 7; ++p)
                EXPECT_NEAR(y(p), -cp.rhs()(x, p), 1e-12);
            // Invert the (2,0) spin block. Each diagonal is the 1.2 gap plus
            // (20|20), and only twice the Coulomb term connects the spins.
            constexpr double det2 = 1.24 * 1.24 - .08 * .08;
            const double a = x == 0 ? -.3 : 0.;
            const double b = x == 1 ? -.2 : 0.;
            EXPECT_NEAR(u(0), (1.24 * a - .08 * b) / det2, 1e-12);
            EXPECT_NEAR(u(5), (1.24 * b - .08 * a) / det2, 1e-12);
        }
    }
}

// A stationary determinant with a negative orbital gap still has a
// nonsingular response equation. For zero ERIs each spin solves gap*u=-F.
TEST(UCphfPack, SolveResolvesNegativeCurvature)
{
    internal::IntegralWorkspace pack;
    pack.n_basis = 2;
    pack.S = xt::eye<double>(2);
    pack.ERI = xt::zeros<double>({2, 2, 2, 2});
    const SlaterDeterminant det{pack.S, {1., 0.}, {1., 0.}, 1, pack.S, {0., 2.}, {1., 0.}, 1};
    xt::xtensor<double, 4> ds = xt::zeros<double>({1, 3, 2, 2});
    auto fa = ds;
    fa(0, 0, 1, 0) = fa(0, 0, 0, 1) = .25;
    internal::UCphfPack cp(det, pack, pack.ERI, ds, fa, ds);
    cp.set_dense_threshold(0);
    cp.solve();
    EXPECT_NEAR(cp.response()(0, 0), .25, 1e-12);
    EXPECT_DOUBLE_EQ(cp.response()(0, 1), 0.);
}
