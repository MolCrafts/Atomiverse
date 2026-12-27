#include "atomiverse/cpu/scf/internal/cphf_pack.h"
#include <gtest/gtest.h>
#include <numeric>
using namespace ATV::cpu::scf;
TEST(CphfPack, ContractDensityResponseMatchesForwardOverlapAndRotation) {
    // Synthetic three-orbital problem with two occupied columns.
    internal::IntegralWorkspace pack;
    pack.S = xt::eye<double>(3);
    pack.ERI = xt::zeros<double>({3, 3, 3, 3});
    SlaterDeterminant det{pack.S, RealVector{-1., -.4, .7},
                          RealVector{1., 1., 0.}, 2};
    internal::OrbitalHessian oh(det, pack.ERI);
    xt::xtensor<double, 4> ds = xt::zeros<double>({1, 3, 3, 3}), df = ds;
    ds(0, 0, 0, 1) = ds(0, 0, 1, 0) = .2;
    ds(0, 1, 2, 0) = ds(0, 1, 0, 2) = .3;
    df(0, 2, 2, 1) = df(0, 2, 1, 2) = .4;
    internal::CphfPack cp(det, oh, pack, pack.ERI, ds, df);
    RealMatrix v = {{.1, .2, .3}, {.2, .4, .5}, {.3, .5, .6}};
    cp.solve();
    for (int threshold : {0, 256}) {
        cp.dense_threshold = threshold;
        auto grad = cp.contract_density_response(v);
        for (int x = 0; x < 3; ++x) {
            auto dp = cp.density_response(x);
            EXPECT_NEAR(grad(0, x),
                        std::inner_product(dp.begin(), dp.end(), v.begin(), 0.),
                        1e-13);
        }
    }
}
