#include "atomiverse/cpu/scf/xc_grid_engine.h"
#include "atomiverse/cuda/scf/internal/lsda_grid.cuh"
#include <gtest/gtest.h>

namespace {
TEST(LsdaGrid, IntegrateMatchesRestrictedCpuWithSignedWeightsAndPartialTile) {
    using namespace ATV::cpu::scf;
    native::Atom atom{8, {}};
    MolecularGrid grid(&atom, 1, GridLevel::MatchPySCF);
    double alpha = 0.8, coeff = 0.7;
    std::vector<native::Shell> shells{{1, &alpha, &coeff, {}, 0, 0},
                                      {1, &alpha, &coeff, {}, 1, 2}};
    using ATV::cpu::xc::XCType;
    for (auto xc : {XCType::LSDA, XCType::PBE}) {
        bool pbe = xc == XCType::PBE;
        XCGridBasis basis;
        basis.build(grid, shells, 2, pbe);
        xt::xtensor<double, 2> spin = {{0.8, 0.12}, {0.12, 0.4}};
        auto ref = evaluate_xc_batched(basis, grid, spin, spin,
                                       ATV::cpu::xc::BuiltinXc(xc),
                                       ATV::electronic::XcSpin::Restricted);

        thrust::device_vector<double> coordinates(6, 0.), exponents(2, alpha),
            coefficients(2, coeff), density(4), potential(4), totals(2);
        thrust::device_vector<int> angular(2), cart(2);
        angular[1] = 1;
        cart[1] = 2;
        for (int i = 0; i < 4; ++i)
            density[i] = 2 * spin.data()[i];
        ATV::cuda::scf::SCFWorkspace w;
        w.n = 2;
        w.natm = 1;
        w.n_prim = 1;
        w.d_atom_pos = w.d_shell_center = coordinates.data().get();
        w.d_shell_alpha = exponents.data().get();
        w.d_shell_coeff = coefficients.data().get();
        w.d_ao_shell = w.d_shell_L = angular.data().get();
        w.d_ao_cart = cart.data().get();
        ATV::cuda::scf::internal::LsdaGrid device;
        device.build(&atom, w, nullptr, pbe);
        cublasHandle_t blas;
        ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
        device.integrate(density.data().get(), potential.data().get(),
                         totals.data().get(), blas, nullptr);
        EXPECT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
        EXPECT_NEAR(double(totals[0]), 2 * ref.n_alpha_integrated, 1e-10);
        EXPECT_NEAR(double(totals[1]), ref.E_xc, 1e-10);
        for (int i = 0; i < 4; ++i)
            EXPECT_NEAR(double(potential[i]), ref.Vxc_alpha.data()[i], 1e-10);
    }
}
} // namespace
