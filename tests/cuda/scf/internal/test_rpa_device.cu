#include "atomiverse/cuda/scf/internal/rpa_device.cuh"
#include <gtest/gtest.h>
#include <limits>
#include <thrust/device_vector.h>

namespace {
using namespace ATV::cuda::scf;
class RpaDevice : public testing::Test {
  protected:
    thrust::device_vector<double> c, eri, eps;
    RpaDevice() : c(9, 0.), eri(81, 0.), eps(3, 0.) {}
    SCFWorkspace ws{};
    void SetUp() override {
        ws.C = c.data().get();
        ws.ERI = eri.data().get();
        ws.eig = eps.data().get();
        ws.n = 2;
        ws.n_occ = 1;
        c[0] = c[3] = 1.;
        eps[1] = 1.;
        eri[10] = 0.25;
    }
};
TEST_F(RpaDevice, DirectRpaSolvesOnePairAndCoupledOccupiedPairs) {
    auto one = internal::direct_rpa(ws, -1.);
    ASSERT_EQ(one.omega_ha.size(), 1u);
    EXPECT_NEAR(one.omega_ha[0], std::sqrt(2.), 1e-13);
    EXPECT_NEAR(one.e_tot, -1. + (std::sqrt(2.) - 1.5) / 2, 1e-13);
    ws.n = 3;
    ws.n_occ = 2;
    c[3] = 0.;
    c[4] = c[8] = 1.;
    eps[1] = 0.;
    eps[2] = 1.;
    // v < o. M = [[2, 0.5], [0.5, 2]] in the two occupied indices.
    eri[20] = eri[50] = 0.25;
    eri[23] = eri[47] = 0.125;
    auto two = internal::direct_rpa(ws, 0.);
    ASSERT_EQ(two.omega_ha.size(), 2u);
    EXPECT_NEAR(two.omega_ha[0], std::sqrt(1.5), 1e-13);
    EXPECT_NEAR(two.omega_ha[1], std::sqrt(2.5), 1e-13);
    EXPECT_NEAR(two.tr_A, 3., 1e-13);
}
TEST_F(RpaDevice, DirectRpaContractsNonsymmetricCoefficientColumns) {
    ws.n = 3;
    // C = [e1,e2,e0]. Pair offsets 7 and 1 give K = [[1/4,1/8],[1/8,1/2]].
    c[0] = c[3] = 0.;
    c[1] = c[5] = c[6] = 1.;
    eps[2] = 2.;
    eri[70] = 0.25;
    eri[16] = eri[64] = 0.125;
    eri[10] = 0.5;
    // D = diag(1,2), M = [[2,sqrt(1/2)],[sqrt(1/2),8]].
    const auto result = internal::direct_rpa(ws, 0.);
    ASSERT_EQ(result.omega_ha.size(), 2u);
    EXPECT_NEAR(result.tr_A, 4.5, 1e-13);
    EXPECT_NEAR(result.omega_ha[0], std::sqrt(5. - std::sqrt(9.5)), 1e-13);
    EXPECT_NEAR(result.omega_ha[1], std::sqrt(5. + std::sqrt(9.5)), 1e-13);
}
TEST_F(RpaDevice, DirectRpaRejectsUnstableAndNonfiniteResponse) {
    eps[1] = 1e-10;
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::runtime_error);
    eps[1] = 1.;
    eri[10] = -0.25;
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::runtime_error);
    eri[10] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::runtime_error);
}
TEST_F(RpaDevice, DirectRpaRejectsInvalidDimensionsBeforeAllocation) {
    ws.n_occ = 2;
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::invalid_argument);
    ws.n = 1291;
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::length_error);
}
} // namespace
