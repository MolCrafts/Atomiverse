#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include "atomiverse/cpu/scf/internal/ea_adc3.h"
#include "support/reference.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>
#include <xtensor/containers/xadapt.hpp>

using ATV::cpu::scf::internal::EaAdc3;
using ATV::cpu::scf::internal::MoBlocks;

namespace
{
class EaAdc3Test : public ::testing::Test
{
  protected:
    MoBlocks g{xt::zeros<double>({1, 1, 2, 2}), xt::zeros<double>({1, 2, 2, 1}), xt::zeros<double>({1, 2, 1, 1}),
               xt::zeros<double>({1, 2, 2, 2}), xt::zeros<double>({1, 1, 1, 1}), xt::zeros<double>({2, 2, 2, 2}),
               xt::zeros<double>({2, 2}),       xt::zeros<double>({2, 2})};
    EaAdc3::Tensor t = xt::zeros<double>({1, 1, 2, 2});
};
} // namespace

TEST_F(EaAdc3Test, ApplyCouplingIsSymmetricInExchangeMetric)
{
    g.ovvv(0, 1, 0, 0) = 1;
    EaAdc3 op(g, t, {-1, 1, 2});
    const auto y = op.apply({1, 0, 0, 0, 0, 0});
    // S on the unit pair (0,1) gives (1 ± sqrt(3))/2.
    EXPECT_NEAR(y[3], (1 + std::numbers::sqrt3) / 2, 1e-14);
    EXPECT_NEAR(y[4], (1 - std::numbers::sqrt3) / 2, 1e-14);
    EXPECT_DOUBLE_EQ(op.apply({0, 0, 0, 1, 0, 0})[0], y[3]);
}

TEST_F(EaAdc3Test, ApplyCombinesParticleLadderAndBothHoleInteractions)
{
    g.direct(1, 1) = 1;
    g.exchange(0, 0) = 0.25;
    g.vvvv(1, 0, 0, 1) = g.vvvv(0, 1, 1, 0) = 0.3;
    EaAdc3 op(g, t, {-1, 1, 2});
    const auto y = op.apply({0, 0, 0, 1, 0, 0});
    // S J_y S projects onto particle 1 with square (1+sqrt(3))/2 squared
    // and off-diagonal -1/2. The orbital gap is 4 Ha.
    EXPECT_NEAR(y[3], 4 - 0.25 + 1 + std::numbers::sqrt3 / 2, 1e-14);
    EXPECT_NEAR(y[4], 0.3 - 0.5, 1e-14);
    EXPECT_DOUBLE_EQ(op.apply({0, 0, 1, 0, 0, 0})[2], 3 - 2 * 0.25);
}

TEST_F(EaAdc3Test, StrengthsIncludeSpinSumAndEqualParticlePairs)
{
    t(0, 0, 0, 0) = 0.25;
    EaAdc3 op(g, t, {-1, 1, 2});
    // With no interaction corrections, the occupied transition is -t
    // and the virtual transition is 1-t²/2.
    const auto p = op.strengths({{0, 0, 1, 0, 0, 0}, {1, 0, 0, 0, 0, 0}});
    EXPECT_DOUBLE_EQ(p[0], 0.125);
    EXPECT_DOUBLE_EQ(p[1], 2. * (1. - 1. / 32) * (1. - 1. / 32));
}

// PySCF 2.15.1, all-electron Cartesian STO-3G, RHF MINAO, conv_tol=1e-11,
// conv_tol_grad=1e-9, no symmetry or fitting. RADC adc(3), ea, full moments.
// Diagonalize RADCEA.gen_matvec on unit columns, sort by signed E (Ha)
// and take P from get_properties. Each input stores mo_energy, MO integrals
// in MoBlocks order, t2[0] and normalized eigenvectors (p, S r), S² = 2I-P_exchange.
// Check each eigenpair by one application, without SCF or a Davidson iteration.
TEST_F(EaAdc3Test, ApplyReproducesPyScfSignedRootsAndStrengths)
{
    struct Root
    {
        double energy_ha;
        double strength;
    };
    atv_test::Reference input("ea_adc3");
    const auto tensor = [&](std::array<std::size_t, 4> shape) -> EaAdc3::Tensor {
        std::vector<double> values;
        input(values);
        return xt::adapt(values, shape);
    };
    const auto check = [&](std::size_t o, std::size_t v, const std::vector<Root>& expected) {
        SCOPED_TRACE(o);
        std::vector<double> eps;
        input(eps);
        ASSERT_EQ(eps.size(), o + v);
        MoBlocks blocks{tensor({o, o, v, v}),
                        tensor({o, v, v, o}),
                        tensor({o, v, o, o}),
                        tensor({o, v, v, v}),
                        tensor({o, o, o, o}),
                        tensor({v, v, v, v}),
                        {},
                        {}};
        input(blocks.direct, blocks.exchange);
        EaAdc3 op(blocks, tensor({o, o, v, v}), xt::adapt(eps));
        std::vector<EaAdc3::Vector> roots;
        input(roots);
        ASSERT_EQ(roots.size(), expected.size());
        for (const auto& root : roots)
        {
            ASSERT_EQ(root.size(), op.diagonal().size());
        }
        const auto strengths = op.strengths(roots);
        ASSERT_EQ(strengths.size(), expected.size());
        for (std::size_t i = 0; i < roots.size(); ++i)
        {
            SCOPED_TRACE(i);
            const auto& x = roots[i];
            auto y = op.apply(x);
            const double energy = std::inner_product(x.begin(), x.end(), y.begin(), 0.);
            EXPECT_NEAR(energy, expected[i].energy_ha, 1e-6);
            EXPECT_NEAR(energy * ATV::units::kHartreeInEv, expected[i].energy_ha * 27.211386245988, 1e-5);
            EXPECT_NEAR(strengths[i], expected[i].strength, 1e-6);
            ATV::cpu::scf::internal::subtract_scaled(y, energy, x);
            EXPECT_LE(std::sqrt(std::inner_product(y.begin(), y.end(), y.begin(), 0.)), 1e-9);
        }
    };
    // HeH+ along z, 0.8 Å.
    check(1, 1, {{-0.18413300957631262, 1.9879377227430381}, {0.8278278105421711, 0.012540933266922325}});
    // O(0,0,.1173) H(0,±.7572,-.4692) in Å, then three copies spaced 4 Å along x.
    check(5, 2,
          {{0.5992057981693262, 1.9310646618594083},
           {0.7233636487538371, 1.887022475369994},
           {1.008278042387895, 0.0006056420720791194},
           {1.0685853977644164, 4.903272272044675e-31}});
    check(15, 6,
          {{0.5960849322314818, 1.9312847721054591},
           {0.5996832696751906, 1.930926735935798},
           {0.6036457880560644, 1.9304424481331406},
           {0.7227914184866385, 1.8870624732182277}});
}
