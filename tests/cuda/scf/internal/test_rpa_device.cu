#include "atomiverse/cpu/scf/internal/orbital_hessian.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cuda/scf/internal/rpa_device.cuh"
#include <gtest/gtest.h>
#include <limits>
#include <thrust/device_vector.h>
#include <vector>

namespace
{
using namespace ATV::cuda::scf;
class RpaDevice : public testing::Test
{
  protected:
    thrust::device_vector<double> c, eri, eps;
    RpaDevice() : c(9, 0.), eri(81, 0.), eps(3, 0.) {}
    SCFWorkspace ws{};
    void SetUp() override
    {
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
TEST_F(RpaDevice, DirectRpaSolvesOnePairAndCoupledOccupiedPairs)
{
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
TEST_F(RpaDevice, DirectRpaContractsNonsymmetricCoefficientColumns)
{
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
TEST_F(RpaDevice, DirectRpaMatchesCpuForUnequalPairStrides)
{
    namespace cpu = ATV::cpu::scf;
    // Both pair indices vary. A cyclic permutation exposes a transposed C,
    // and distinct gaps expose a mismatch between the gap and ERI strides.
    constexpr int n = 5;
    cpu::RealMatrix coeff = xt::zeros<double>({n, n});
    std::vector<double> columns(n * n);
    for (int j = 0; j < n; ++j)
    {
        const int row = (j + 1) % n;
        coeff(row, j) = columns[row + n * j] = 1.;
    }
    const cpu::RealVector energies = {-1., -0.7, -0.2, 0.4, 1.2};
    const cpu::SlaterDeterminant det{coeff, energies, cpu::RealVector{1., 1., 1., 0., 0.}, 3};
    // Symmetric rank-one Coulomb tensor, invariant under axis reversal.
    xt::xtensor<double, 4> ao = xt::zeros<double>({n, n, n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                for (int l = 0; l < n; ++l)
                    ao(i, j, k, l) = (1 + i + j) * (1 + k + l) / 256.;
            }
        }
    }
    const cpu::internal::OrbitalHessian h{det, ao};
    const auto reference = h.direct_rpa(cpu::internal::Channel::singlet, 0.);
    c.assign(columns.begin(), columns.end());
    eps.assign(energies.data(), energies.data() + n);
    eri.assign(ao.data(), ao.data() + ao.size());
    ws.C = c.data().get();
    ws.eig = eps.data().get();
    ws.ERI = eri.data().get();
    ws.n = n;
    ws.n_occ = 3;
    const auto result = internal::direct_rpa(ws, -4.);
    ASSERT_EQ(result.omega_ha.size(), reference.omega.size());
    for (size_t p = 0; p < reference.omega.size(); ++p)
        EXPECT_NEAR(result.omega_ha[p], reference.omega(p), 1e-13);
    EXPECT_NEAR(result.tr_A, reference.tr_A, 1e-13);
    EXPECT_NEAR(result.e_corr, reference.e_c, 1e-13);
    EXPECT_NEAR(result.e_tot, -4. + reference.e_c, 1e-13);
}
TEST_F(RpaDevice, DirectRpaRejectsUnstableAndNonfiniteResponse)
{
    eps[1] = 1e-10;
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::runtime_error);
    eps[1] = 1.;
    eri[10] = -0.25;
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::runtime_error);
    eri[10] = -0.25 + 1e-12; // Positive squared root below the stability floor.
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::runtime_error);
    eri[10] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::runtime_error);
}
TEST_F(RpaDevice, DirectRpaRejectsInvalidDimensionsBeforeAllocation)
{
    ws.n_occ = 2;
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::invalid_argument);
    ws.n = 1291;
    EXPECT_THROW(internal::direct_rpa(ws, 0.), std::length_error);
}
} // namespace
