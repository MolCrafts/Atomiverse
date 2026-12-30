#include "atomiverse/cpu/scf/internal/cphf_pack.h"
#include "atomiverse/cpu/scf/internal/x2c_hessian.h"
#include "cpu/scf/mean_field_helpers.h"
#include <gtest/gtest.h>
#include <numeric>
#include <stdexcept>
using namespace ATV::cpu::scf;
TEST(CphfPack, ContractDensityResponseMatchesForwardOverlapAndRotation)
{
    // Synthetic three-orbital problem with two occupied columns.
    internal::IntegralWorkspace pack;
    pack.S = xt::eye<double>(3);
    pack.ERI = xt::zeros<double>({3, 3, 3, 3});
    SlaterDeterminant det{pack.S, RealVector{-1., -.4, .7}, RealVector{1., 1., 0.}, 2};
    internal::OrbitalHessian oh(det, pack.ERI);
    xt::xtensor<double, 4> ds = xt::zeros<double>({1, 3, 3, 3});
    xt::xtensor<double, 4> df = ds;
    ds(0, 0, 0, 1) = ds(0, 0, 1, 0) = .2;
    ds(0, 1, 2, 0) = ds(0, 1, 0, 2) = .3;
    df(0, 2, 2, 1) = df(0, 2, 1, 2) = .4;
    internal::CphfPack cp(det, oh, pack, pack.ERI, ds, df);
    RealMatrix v = {{.1, .2, .3}, {.2, .4, .5}, {.3, .5, .6}};
    cp.solve();
    for (int threshold : {0, 256})
    {
        cp.set_dense_threshold(threshold);
        auto grad = cp.contract_density_response(v);
        for (int x = 0; x < 3; ++x)
        {
            auto dp = cp.density_response(x);
            EXPECT_NEAR(grad(0, x), std::inner_product(dp.begin(), dp.end(), v.begin(), 0.), 1e-13);
        }
    }
}

TEST(CphfPack, SolveIterativeSatisfiesSingletEquationsForEachPerturbation)
{
    internal::IntegralWorkspace pack;
    pack.S = xt::eye<double>(3);
    pack.ERI = xt::zeros<double>({3, 3, 3, 3});
    // A separable ERI with nonzero coupling between the two rotations.
    RealMatrix q = {{.3, .1, .2}, {.1, .4, 0.}, {.2, 0., .2}};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            for (int k = 0; k < 3; ++k)
            {
                for (int l = 0; l < 3; ++l)
                    pack.ERI(i, j, k, l) = q(i, j) * q(k, l);
            }
        }
    }
    SlaterDeterminant det{pack.S, RealVector{-1., .4, .7}, RealVector{1., 0., 0.}, 1};
    internal::OrbitalHessian oh(det, pack.ERI);
    xt::xtensor<double, 4> ds = xt::zeros<double>({1, 3, 3, 3});
    xt::xtensor<double, 4> df = ds;
    df(0, 0, 1, 0) = df(0, 0, 0, 1) = .3;
    df(0, 1, 2, 0) = df(0, 1, 0, 2) = -.4;
    internal::CphfPack cp(det, oh, pack, pack.ERI, ds, df);
    cp.set_dense_threshold(0);
    cp.solve();
    EXPECT_EQ(cp.iterations(), 2);
    for (int x = 0; x < 3; ++x)
    {
        const auto lhs = cp.apply_lhs({cp.response()(x, 0), cp.response()(x, 1)});
        for (int p = 0; p < 2; ++p)
            EXPECT_NEAR(lhs(p), -cp.rhs()(x, p), internal::CphfPack::cg_tol);
    }
}

TEST(CphfPack, HessianRejectsMismatchedX2cWorkspace)
{
    const auto frame = atv_test::scf::make_h2_frame();
    const internal::X2cHessian core;
    const xt::xtensor<double, 4> zero = xt::zeros<double>({2, 3, 2, 2});
    for (bool pvp : {false, true})
    {
        const internal::IntegralWorkspace pack{frame, BasisSet::STO3G, 0, true, {}, {}, pvp};
        const SlaterDeterminant det{pack.S, RealVector{-1., .5}, RealVector{1., 0.}, 1};
        const internal::OrbitalHessian oh{det, pack.ERI};
        internal::CphfPack cp{det, oh, pack, pack.ERI, zero, zero};
        cp.solve();
        EXPECT_THROW((void)cp.hessian(pvp ? nullptr : &core), std::invalid_argument);
    }
}
