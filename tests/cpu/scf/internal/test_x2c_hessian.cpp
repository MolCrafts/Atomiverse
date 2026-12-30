/// @brief Contracted core curvatures without an SCF solve.
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/x2c_hessian.h"
#include "support/reference.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;

// PySCF 2.15.1, neutral singlets, point nuclei, Cartesian 6-31G.
// x2c.sfx2c1e_hess.hcore_hess_generator, 1E, xuncontract=False,
// c=137.03599967994. H2 uses hessian.rhf.Hessian.hcore_generator.
// Tables use [atom,axis,atom,axis,mu,nu] in Hartree/bohr².
// For water, swap the Cartesian axes of int1e_ippnucpip and int1e_ipprinvpip
// into bra,ket order before assembly. Fourth-order differences of the core
// gradient (0.002 bohr) confirm this ordering to 3e-11 Ha/bohr².
double compare_core(int element, const std::vector<std::array<double, 3>>& xyz, const std::string& name, double c)
{
    cpu::Frame frame(static_cast<int>(xyz.size()));
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? element : 1;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    frame.box = cpu::Box::cubic(20.);
    const cpu::scf::internal::IntegralWorkspace p{frame, BasisSet::Pople631G, 0, false, {}, {}, true};
    const IntegralDerivPack first{p};
    const IntegralSecondDerivPack second{p};
    cpu::scf::internal::X2cHessian core;
    cpu::scf::internal::x2c_hcore_gradient(p.S, p.T, p.V, p.W, first.dS, first.dT, first.dV, pvp_nuclear_deriv(p), c,
                                           &core);
    const auto ref = atv_test::Reference::load<std::vector<double>>("x2c_hessian_" + name);
    const int n = p.n_basis;
    const int dim = 3 * frame.nlocal();
    std::vector<double> values;
    double error = 0;
    for (int x = 0; x < dim; ++x)
    {
        for (int y = 0; y < dim; ++y)
        {
            const auto h = core.block(second, x, y);
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < n; ++j)
                {
                    // The reference normalizes each contraction. S_ii is
                    // invariant to translations of its own centre.
                    const double norm = std::sqrt(p.S(i, i) * p.S(j, j));
                    const double v = h(i, j) / norm;
                    EXPECT_NEAR(v, h(j, i) / norm, 1e-10);
                    if (y < x)
                    {
                        EXPECT_NEAR(v, values.at(((y * dim + x) * n + i) * n + j), 1e-9);
                    }
                    error = std::max(error, std::abs(v - ref.at(values.size())));
                    values.push_back(v);
                }
            }
        }
        for (int d = 0; d < 3; ++d)
        {
            for (int ij = 0; ij < n * n; ++ij)
            {
                double sum = 0;
                for (int y = d; y < dim; y += 3)
                    sum += values.at((x * dim + y) * n * n + ij);
                EXPECT_NEAR(sum, 0., 1e-9);
            }
        }
    }
    EXPECT_EQ(values.size(), ref.size());
    testing::Test::RecordProperty("max_error_pico_ha_bohr2_" + name, std::to_string(error * 1e12));
    return error;
}

TEST(X2cHessian, BlockMatchesOffAxisHCl)
{
    EXPECT_LE(compare_core(17, {{0, 0, 0}, {.36, -.48, 1.20}}, "hcl", cpu::scf::internal::kLightSpeedAU), 2e-6);
}

TEST(X2cHessian, BlockMatchesNoncollinearWater)
{
    EXPECT_LE(
        compare_core(8, {{0, 0, 0}, {.12, .76, .56}, {-.18, -.72, .62}}, "h2o", cpu::scf::internal::kLightSpeedAU),
        2e-6);
}

TEST(X2cHessian, BlockApproachesNonrelativisticHydrogenAsInverseLightSpeedSquared)
{
    const auto error = [](double c) { return compare_core(1, {{0, 0, 0}, {0, 0, .78}}, "h2_nr", c); };
    EXPECT_NEAR(error(100.) / error(200.), 4., 0.01);
    EXPECT_LE(error(1000.), 2e-6);
}
} // namespace
