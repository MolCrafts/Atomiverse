#include "atomiverse/cpu/scf/internal/ccsd_t_gradient.h"

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/ccsd_lambda.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "cpu/scf/mean_field_helpers.h"
#include "support/reference.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <utility>
#include <vector>
#include <xtensor/containers/xadapt.hpp>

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
    constexpr double force = ATV::units::kHartreePerBohrInEvPerAngstrom;
    EXPECT_NEAR(result.forces(0, 2) / force, -.06445128537927818, 1e-8);
    EXPECT_NEAR(result.forces(1, 2) / force, .06445128537927818, 1e-8);
}

TEST(CcsdTGradient, CcsdTGradientContractsBothOrdersOfTheVirtualPair)
{
    // PySCF 2.15.1, neutral singlets, Cartesian 6-31G, coordinates in Bohr.
    // RHF 1e guess, DIIS(8) from 1, 1e-12 Ha / 1e-10 gradient. All-electron
    // CCSD DIIS(8) 1e-12 Ha / 1e-10 norm, ccsd_t_lambda.kernel tol=1e-10.
    // Fixed mo_coeff, mo_energy, t1, flat t2, l1, flat l2 and RHF e_tot per
    // molecule. Pins below are m.e_tot + m.ccsd_t(), m.ccsd_t() and
    // -grad.ccsd_t.Gradients(m).kernel(l1=l1, l2=l2) in Ha and Ha/Bohr.
    atv_test::Reference input("ccsd_t_gradient");
    using Matrix = xt::xtensor<double, 2>;
    const auto check = [&](const Matrix& atoms, double energy, double increment, const Matrix& forces) {
        ATV::cpu::Frame frame(static_cast<int>(atoms.shape(0)));
        for (std::size_t i = 0; i < atoms.shape(0); ++i)
        {
            frame.span(ATV::kAtom_atomic_number)[i] = static_cast<int>(atoms(i, 0));
            frame.span(ATV::kAtom_x)[i] = atoms(i, 1) * ATV::units::kBohrInAngstrom;
            frame.span(ATV::kAtom_y)[i] = atoms(i, 2) * ATV::units::kBohrInAngstrom;
            frame.span(ATV::kAtom_z)[i] = atoms(i, 3) * ATV::units::kBohrInAngstrom;
        }
        Matrix coeff;
        Matrix t1;
        Matrix l1;
        std::vector<double> eps;
        std::vector<double> t2;
        std::vector<double> l2;
        double hf = 0.;
        input(coeff, eps, t1, t2, l1, l2, hf);
        RealVector occupations = xt::zeros<double>({eps.size()});
        std::fill_n(occupations.begin(), t1.shape(0), 1.);
        const SlaterDeterminant det(coeff, xt::adapt(eps), occupations, static_cast<int>(t1.shape(0)));
        const internal::IntegralWorkspace ints(frame, BasisSet::Pople631G, 0, true);
        CcsdSpatialCycle right(ints.view(), det, hf, 0);
        right.t1 = t1;
        ASSERT_EQ(t2.size(), right.t2.size());
        ASSERT_EQ(l2.size(), right.t2.size());
        std::ranges::copy(t2, right.t2.begin());
        internal::TriplesResponse response;
        const double correction = right.triples(&response);
        const double total = hf + right.energy() + correction;
        EXPECT_NEAR(correction, increment, 1e-8);
        EXPECT_NEAR(total, energy, 1e-8);
        internal::CcsdLambda left(right, &response);
        left.update(l1, xt::adapt(l2, right.t2.shape()));
        const auto result = internal::ccsd_t_gradient(frame, ints.view(), det,
                                                      left.density(xt::eye<double>(eps.size()), 0), response, total);
        for (std::size_t i = 0; i < forces.shape(0); ++i)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                EXPECT_NEAR(result.forces(i, axis) / ATV::units::kHartreePerBohrInEvPerAngstrom, forces(i, axis), 1e-6);
            }
        }
    };
    check({{8, 0., 0., 0.}, {1, 1.49, .18, 1.10}, {1, -1.32, -.31, 1.37}}, -76.11789559026083, -.0011700106697602154,
          {{-.017196026986516566, -.005536197583652563, .041173488906358635},
           {.011259241084929705, .002666918325469947, -.012039303276236701},
           {.005936785901588859, .0028692792581827553, -.029134185630121934}});
    check({{1, 0., 0., 0.}, {9, .36, -.48, 1.80}}, -100.11382918590729, -.0007709083915147632,
          {{.00826152341710823, -.011015364556144491, .04130761708554109},
           {-.008261523417107897, .011015364556144935, -.041307617085545534}});
}
} // namespace
