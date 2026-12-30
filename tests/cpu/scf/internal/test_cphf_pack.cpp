#include "atomiverse/cpu/scf/internal/cphf_pack.h"
#include "atomiverse/cpu/scf/internal/x2c_hessian.h"
#include "cpu/scf/mean_field_helpers.h"
#include "fock_build_helpers.h"
#include "hessian_helpers.h"
#include "support/reference.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <xtensor/containers/xadapt.hpp>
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

// PySCF 2.15.1 RHF.sfx2c1e(), neutral singlets in Å, Cartesian 6-31G,
// 1E, xuncontract=False, c=137.03599967994, conv_tol=1e-11,
// conv_tol_grad=1e-8, conv_tol_cpscf=1e-12/natm. Each table holds mo_coeff,
// mo_energy and Hessian.kernel().transpose(0,2,1,3) in atomic units.
// For water, transpose the spatial indices of int1e_ippnucpip and
// int1e_ipprinvpip to bra,ket order. Fourth-order gradient differences
// at 0.002 bohr agree to 2.5e-8 Ha/bohr², versus 4.8e-6 without it.
TEST(CphfPack, HessianMatchesRelaxedX2cResponse)
{
    const auto check = [](const ATV::cpu::Frame& frame, const std::string& name, double e_tot) {
        SCOPED_TRACE(name);
        internal::IntegralWorkspace pack{frame, BasisSet::Pople631G, 0, true, {}, {}, true};
        pack.Hcore = internal::X2cWorkspace(pack.S, pack.T, pack.V, pack.W).hcore();
        xt::xtensor<double, 2> coeff;
        xt::xtensor<double, 2> expected;
        std::vector<double> eps;
        atv_test::Reference pin("x2c_relaxed_" + name);
        pin(coeff, eps, expected);
        ASSERT_EQ(coeff.shape(), pack.S.shape());
        // Convert the fixed MOs from unit-normalized contractions.
        for (int i = 0; i < pack.n_basis; ++i)
        {
            const double norm = std::sqrt(pack.S(i, i));
            for (int j = 0; j < pack.n_basis; ++j)
                coeff(i, j) /= norm;
        }
        RealVector occ = xt::zeros<double>({pack.n_basis});
        std::fill_n(occ.begin(), pack.n_occ(), 1.);
        const SlaterDeterminant det{coeff, xt::adapt(eps), occ, pack.n_occ()};
        const auto density = det.density_total();
        const auto fock = atv_test::scf::closed_shell_fock(pack, density);
        const double energy = .5 * xt::sum((pack.Hcore + fock) * density)() + pack.V_nuc;
        EXPECT_NEAR(energy, e_tot, 1e-8);

        const IntegralDerivPack first{pack};
        internal::X2cHessian core;
        auto df = internal::x2c_hcore_gradient(pack.S, pack.T, pack.V, pack.W, first.dS, first.dT, first.dV,
                                               pvp_nuclear_deriv(pack), internal::kLightSpeedAU, &core);
        accumulate_two_electron_fock_derivative(df, pack, density);
        const internal::OrbitalHessian oh{det, pack.ERI};
        internal::CphfPack cp{det, oh, pack, pack.ERI, first.dS, df};
        cp.solve();
        const auto h = cp.hessian(&core);
        ASSERT_EQ(h.shape(), expected.shape());
        for (std::size_t i = 0; i < h.size(); ++i)
            EXPECT_NEAR(h.data()[i], expected.data()[i], 2e-6) << "entry " << i;
        testing::Test::RecordProperty("max_error_pico_ha_bohr2_" + name,
                                      std::to_string(1e12 * xt::amax(xt::abs(h - expected))()));
    };
    check(atv_test::x2c_hessian_frame(17, {{0, 0, 0}, {.36, -.48, 1.20}}), "hcl", -461.4930752506518);
    check(atv_test::x2c_hessian_frame(8, {{0, 0, 0}, {.12, .76, .56}, {-.18, -.72, .62}}), "h2o", -76.03843258939887);
}
