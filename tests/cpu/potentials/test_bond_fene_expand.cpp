#include <cmath>
#include <gtest/gtest.h>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/bond_fene_expand.h"

using namespace ATV;

namespace
{
struct BondFeneExpand : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{2};

    void SetUp() override
    {
        f.box = cpu::Box::cubic(12);
        for (int i = 0; i < 2; ++i)
        {
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_x)[i] = i;
            f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
        }
        f.rebuild_tag_index(0, 2);
        f.add_bond(0, 1, 0);
    }

    void launch(double delta, double epsilon = 1, double r0 = 1.5)
    {
        cpu::BondFeneExpand bond({30}, {r0}, {epsilon}, {1}, {delta});
        bond.build({ctx, f});
        f.meta.get(kEnergy) = f.meta.get(kEnergyBond) = 0;
        f.meta.get(kStress).fill(0);
        for (int i = 0; i < 2; ++i)
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        bond.launch({ctx, f, 0, 0, true, true});
        bond.destroy({ctx, f});
    }
};

TEST_F(BondFeneExpand, ConstructorRejectsInvalidCoefficients)
{
    using B = cpu::BondFeneExpand;
    EXPECT_THROW(B({}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(B({30}, {1.5}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(B({30}, {1.5}, {-1}, {1}), std::invalid_argument);
    EXPECT_THROW(B({}, {}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(B({30}, {1.5}, {1}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(B({0}, {1.5}, {1}, {1}, {0}), std::invalid_argument);
    EXPECT_THROW(B({30}, {0}, {1}, {1}, {0}), std::invalid_argument);
    EXPECT_THROW(B({30}, {1.5}, {-1}, {1}, {0}), std::invalid_argument);
    EXPECT_THROW(B({30}, {1.5}, {1}, {0}, {0}), std::invalid_argument);
    EXPECT_THROW(B({30}, {1.5}, {1}, {1}, {INFINITY}), std::invalid_argument);
    EXPECT_THROW(B({NAN}, {1.5}, {1}, {1}, {0}), std::invalid_argument);
}

TEST_F(BondFeneExpand, LaunchProjectsSignedDerivativeAndPhysicalVirial)
{
    for (double delta : {0., 2.})
    {
        launch(delta);
        EXPECT_NEAR(f.meta.get(kEnergyBond), 1 - 33.75 * std::log(5. / 9), 1e-12);
        EXPECT_NEAR(f.span(kAtom_fx)[0], 30 * (1 - delta), 1e-12);
        EXPECT_EQ(f.span(kAtom_fx)[0], -f.span(kAtom_fx)[1]);
    }
    // Displacement (3,4,0)/4 has length 1.25. At s=1 the radial derivative is 54-24.
    f.span(kAtom_x)[1] = 0.75;
    f.span(kAtom_y)[1] = 1;
    launch(0.25);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 18, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fy)[0], 24, 1e-12);
    EXPECT_NEAR(f.meta.get(kStress)[3], -18, 1e-12);
}

TEST_F(BondFeneExpand, LaunchAccumulatesSharedEndpointsAcrossTypesAndImages)
{
    constexpr int count = 20;
    cpu::Frame chain(count);
    chain.box = cpu::Box::cubic(10);
    for (int i = 0; i < count; ++i)
    {
        chain.span(kAtom_tag)[i] = i;
        chain.span(kAtom_x)[i] = 1.25 * (i % 8);
        chain.span(kAtom_y)[i] = chain.span(kAtom_z)[i] = 0;
        chain.span(kAtom_fx)[i] = 0;
        chain.span(kAtom_fy)[i] = chain.span(kAtom_fz)[i] = 0;
    }
    chain.rebuild_tag_index(0, count);
    for (int i = 0; i < count - 1; ++i)
        chain.add_bond(i, i + 1, static_cast<int>(i >= 10));
    // Both types have |s|=1. Their opposite forces cancel within
    // each chain segment and add at the junction.
    cpu::BondFeneExpand bond({30, 30}, {1.5, 1.5}, {1, 1}, {1, 1}, {0.25, 2.25});
    bond.build({ctx, chain});
    chain.meta.get(kEnergy) = chain.meta.get(kEnergyBond) = 0;
    chain.meta.get(kStress).fill(0);
    bond.launch({ctx, chain, 0, 0, true, true});
    for (int i = 0; i < count; ++i)
    {
        const double expected = i == 10 ? -60 : (i == 0 || i == count - 1 ? 30 : 0);
        EXPECT_NEAR(chain.span(kAtom_fx)[i], expected, 1e-12);
    }
    EXPECT_NEAR(chain.meta.get(kStress)[0], -37.5, 1e-12);
    EXPECT_NEAR(chain.meta.get(kEnergyBond), 19 * (1 - 33.75 * std::log(5. / 9)), 1e-12);
    bond.destroy({ctx, chain});
}

TEST_F(BondFeneExpand, LaunchAppliesBondedCoreByTypeAtZeroOffset)
{
    // Unit-spaced chain. The FENE tension is K/(1-1/R0²) = 54.
    // At r = sigma the WCA core adds epsilon and reduces the tension by 24 epsilon.
    constexpr int count = 17;
    cpu::Frame chain(count);
    chain.box = cpu::Box::cubic(24);
    for (int i = 0; i < count; ++i)
    {
        chain.span(kAtom_tag)[i] = i;
        chain.span(kAtom_x)[i] = i;
        chain.span(kAtom_y)[i] = chain.span(kAtom_z)[i] = 0;
        chain.span(kAtom_fx)[i] = chain.span(kAtom_fy)[i] = chain.span(kAtom_fz)[i] = 0;
    }
    chain.rebuild_tag_index(0, count);
    for (int i = 0; i < count - 1; ++i)
        chain.add_bond(i, i + 1, static_cast<int>(i >= 8));
    cpu::BondFeneExpand bond({30, 30}, {1.5, 1.5}, {0.8, 0}, {1, 1});
    bond.build({ctx, chain});
    chain.meta.get(kEnergy) = chain.meta.get(kEnergyBond) = 0;
    chain.meta.get(kStress).fill(0);
    bond.launch({ctx, chain, 0, 0, true, true});
    EXPECT_NEAR(chain.meta.get(kEnergyBond), 8 * 0.8 - 16 * 33.75 * std::log(5. / 9), 1e-12);
    EXPECT_EQ(chain.meta.get(kEnergy), chain.meta.get(kEnergyBond));
    EXPECT_NEAR(chain.meta.get(kStress)[0], -8 * (34.8 + 54), 1e-12);
    for (int k = 1; k < 6; ++k)
        EXPECT_EQ(chain.meta.get(kStress)[k], 0);
    for (int i = 0; i < count; ++i)
    {
        const double expected = i == 0 ? 34.8 : (i == 8 ? 19.2 : (i == count - 1 ? -54 : 0));
        EXPECT_NEAR(chain.span(kAtom_fx)[i], expected, 1e-12);
        EXPECT_EQ(chain.span(kAtom_fy)[i], 0);
        EXPECT_EQ(chain.span(kAtom_fz)[i], 0);
    }
    bond.destroy({ctx, chain});
}

TEST_F(BondFeneExpand, LaunchTruncatesCoreAtMinimum)
{
    const double cut = std::pow(2., 1. / 6);
    for (double r : {cut - 0.01, cut, cut + 0.01})
    {
        f.span(kAtom_x)[1] = r;
        launch(0, 0);
        const auto spring = f.meta.get(kEnergy);
        launch(0);
        EXPECT_NEAR(f.meta.get(kEnergy) - spring, r < cut ? std::pow(2 / std::pow(r, 6) - 1, 2) : 0, 1e-12);
    }
}

TEST_F(BondFeneExpand, LaunchClampsStretchedSpring)
{
    f.span(kAtom_x)[1] = 1.5;
    launch(0);
    EXPECT_NEAR(f.meta.get(kEnergy), -33.75 * std::log(0.1), 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 450, 1e-12);
    f.span(kAtom_x)[1] = 1;
    launch(-0.5);
    EXPECT_NEAR(f.meta.get(kEnergy), -33.75 * std::log(0.1), 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 450, 1e-12);
}

TEST_F(BondFeneExpand, LaunchRejectsSingularOrOverstretchedGeometry)
{
    EXPECT_THROW(launch(1), std::runtime_error);
    EXPECT_THROW(launch(-2), std::runtime_error);
    EXPECT_THROW(launch(-2.5, 1, 1.75), std::runtime_error);
    EXPECT_THROW(launch(4.5, 1, 1.75), std::runtime_error);
    f.span(kAtom_x)[1] = 3;
    EXPECT_THROW(launch(0), std::runtime_error);
    f.span(kAtom_x)[1] = 0;
    EXPECT_THROW(launch(0), std::runtime_error);
    EXPECT_THROW(launch(0.5), std::runtime_error);
    f.span(kAtom_x)[1] = NAN;
    EXPECT_THROW(launch(0), std::runtime_error);
    EXPECT_THROW(launch(0.5), std::runtime_error);
}

TEST_F(BondFeneExpand, LaunchRejectsInvalidTopology)
{
    f.span(kAtom_bond_type)(0, 0) = 1;
    EXPECT_THROW(launch(0), std::runtime_error);
    f.span(kAtom_bond_type)(0, 0) = 0;
    f.span(kAtom_bond_atom)(0, 0) = 42;
    EXPECT_THROW(launch(0), std::runtime_error);
}
} // namespace
