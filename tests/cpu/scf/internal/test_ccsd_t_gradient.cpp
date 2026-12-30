#include "atomiverse/cpu/scf/internal/ccsd_t_gradient.h"

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "cpu/scf/mean_field_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <utility>

namespace
{
using namespace ATV::cpu::scf;

TEST(CcsdTGradient, CcsdTGradientContractsFixedDensitiesAndResponse)
{
    // PySCF 2.15.1, Cartesian STO-3G H2 at R = 1.4 Bohr. RHF orbital
    // energies and gerade/ungerade orbitals normalized in the AO metric.
    const auto frame = atv_test::scf::make_h2_frame(1.4 * ATV::units::kBohrInAngstrom);
    const internal::IntegralWorkspace ints(frame, BasisSet::STO3G, 0, true);
    const double g = 1. / std::sqrt(2 * (ints.S(0, 0) + ints.S(0, 1)));
    const double u = 1. / std::sqrt(2 * (ints.S(0, 0) - ints.S(0, 1)));
    const SlaterDeterminant det({{g, u}, {g, -u}}, {-.5782029775124481, .6702677682737361}, {1, 0}, 1);

    // Fix the pair transfer independently of the ordered integral response.
    CCSDDensityResult density;
    density.rdm1 = {{1.9, 0.}, {0., .1}};
    density.rdm2 = xt::zeros<double>({2, 2, 2, 2});
    density.rdm2(0, 0, 0, 0) = 1.9;
    density.rdm2(1, 1, 1, 1) = .1;
    density.rdm2(0, 1, 0, 1) = density.rdm2(1, 0, 1, 0) = -.3;
    internal::TriplesResponse response;
    response.fock = {{-.02, 0.}, {0., .02}};
    response.integral = xt::zeros<double>({2, 2, 2, 2});
    response.integral(1, 1, 0, 0) = .04;

    // Five-point dE/dR (h = .001 Bohr) using PySCF RHF get_hcore,
    // mo_energy and ao2mo.kernel at each displacement. E = 1/R +
    // 1.9 hgg + .1 huu + .95 (gg|gg) + .05 (uu|uu) - .3 (gu|gu)
    // + .02 (eps_u - eps_g) + .04 (uu|gg).
    const auto result =
        internal::ccsd_t_gradient(frame, ints.view(), det, std::move(density), response, -1.0407151855719408);
    constexpr double force = ATV::units::kHartreeInEv / ATV::units::kBohrInAngstrom;
    EXPECT_NEAR(result.forces(0, 2) / force, -.06445128537927818, 1e-8);
    EXPECT_NEAR(result.forces(1, 2) / force, .06445128537927818, 1e-8);
}
} // namespace
