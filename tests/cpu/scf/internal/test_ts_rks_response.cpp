#include "atomiverse/cpu/scf/internal/ts_rks_response.h"

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/xc_response_kernel.h"
#include "atomiverse/cpu/scf/rks.h"
#include <gtest/gtest.h>

using namespace ATV;
using namespace ATV::cpu::scf;

namespace
{
// PySCF 2.15.1 RKS/PBE, level 3, STO-3G, conventional Coulomb,
// conv_tol=1e-11 Ha, conv_tol_grad=1e-10, small_rho_cutoff=0.
// H2 along z at 1.4 Bohr. mo_coeff and mo_energy of the singlet.
const SlaterDeterminant det{{{0.548934040399635, 1.2114640735434785}, {0.548934040399635, -1.2114640735434785}},
                            {-0.35944006046727545, 0.3829518827286819},
                            {1., 0.},
                            1};

void place_hydrogen(cpu::Frame& frame, int atom, double z_bohr)
{
    frame.span(kAtom_atomic_number)[atom] = 1;
    frame.span(kAtom_z)[atom] = units::convert(z_bohr, units::Length::Bohr, units::Length::Angstrom);
}

TEST(TsRksResponse, ApplyLhsMatchesSingletResponse)
{
    cpu::Frame frame(2);
    place_hydrogen(frame, 0, 0.);
    place_hydrogen(frame, 1, 1.4);
    internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
    internal::ExactJK jk;
    jk.prepare(ints);
    const internal::XcResponseKernel kernel(det, ints, cpu::xc::XCType::PBE,
                                            MolecularGrid(ints.view().atoms.data(), 2, GridLevel::Fine),
                                            internal::Channel::singlet);
    const internal::TsRksResponse response(det, ints);
    // epsilon_v - epsilon_o + Cv^T mf.gen_response(hermi=1)(2*(D+D^T)) Co, D=Cv Co^T.
    EXPECT_NEAR(response.apply_lhs({1.}, jk, kernel)(0), 1.1822002356931927, 2e-6);
}

TEST(TsRksResponse, ContractDensityResponseIncludesMetricAtZeroRotation)
{
    cpu::Frame frame(2);
    place_hydrogen(frame, 0, 0.);
    place_hydrogen(frame, 1, 1.4);
    internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
    const internal::TsRksResponse response(det, ints);
    // For V=I, Cv^T V Co vanishes by parity, but Tr(P)=2/(1+S12).
    // PySCF 2.15.1 get_ovlp and int1e_ipovlp for the H2 above.
    constexpr double overlap = 0.659318206134864;
    constexpr double derivative = -0.34622766394654747;
    constexpr double expected = -2 * derivative / ((1 + overlap) * (1 + overlap));
    const RKS rks{BasisSet::STO3G, cpu::xc::XCType::PBE};
    const auto grad = response.contract_density_response(frame, rks, xt::eye<double>(2));
    EXPECT_NEAR(grad(1, 2), expected, 2e-6);
    EXPECT_NEAR(grad(0, 2), -expected, 2e-6);
}

TEST(TsRksResponse, ContractDensityResponseRejectsExchangeOverride)
{
    cpu::Frame frame(2);
    place_hydrogen(frame, 0, 0.);
    place_hydrogen(frame, 1, 1.4);
    internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
    const internal::TsRksResponse response(det, ints);
    RKS rks{BasisSet::STO3G, cpu::xc::XCType::PBE};
    rks.set_exact_exchange(0.25);
    EXPECT_THROW((void)response.contract_density_response(frame, rks, xt::eye<double>(2)), std::invalid_argument);
}

TEST(TsRksResponse, ContractDensityResponseMatchesRelaxedDensityDerivative)
{
    // PySCF 2.15.1, same settings as H2. Singlet H4 on z in Bohr.
    // Differentiate 0.001 * make_rdm1()[1,1] with fourth-order stencils
    // at 0.001 and 0.0005 Bohr. The estimates agree within 2e-14 Ha/Bohr.
    constexpr double z[] = {0, 1.4, 5, 6.55};
    cpu::Frame chain(4);
    for (int a = 0; a < 4; ++a)
        place_hydrogen(chain, a, z[a]);
    const SlaterDeterminant reference{
        {{0.4559146662699778, -0.30637670215537277, 0.6713057992973379, -1.013798931043965},
         {0.48669764417172884, -0.2560837378884968, -0.5753691343260746, 1.089284812537983},
         {0.2778339821790111, 0.48437025917964155, -0.8829655416634734, -0.735357586093336},
         {0.22912343826445974, 0.5088243468871017, 0.9436751587197714, 0.626471246743482}},
        {-0.37347186528069587, -0.327906681509557, 0.2718694140244725, 0.4484789994827941},
        {1., 1., 0., 0.},
        2};
    internal::IntegralWorkspace ints(chain, BasisSet::STO3G);
    const internal::TsRksResponse response(reference, ints);
    RealMatrix potential = xt::zeros<double>({4, 4});
    potential(1, 1) = 0.001;
    const RKS rks{BasisSet::STO3G, cpu::xc::XCType::PBE};
    const auto grad = response.contract_density_response(chain, rks, potential);
    // Halving V halves the physical perturbation at the same dimensionless step.
    const auto half = response.contract_density_response(chain, rks, 0.5 * potential);
    constexpr double expected[] = {-0.0001209372912722574, 0.00012171087159512158, -6.801899693263032e-7,
                                   -9.339036573516198e-8};
    for (int a = 0; a < 4; ++a)
    {
        EXPECT_NEAR(grad(a, 2), expected[a], 1e-8);
        EXPECT_NEAR(2 * half(a, 2), expected[a], 1e-8);
        EXPECT_NEAR(grad(a, 0), 0., 2e-6);
        EXPECT_NEAR(grad(a, 1), 0., 2e-6);
    }
}
} // namespace
