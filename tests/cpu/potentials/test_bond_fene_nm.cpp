#include "atomiverse/cpu/potentials/bond_fene_nm.h"
#include "force_determinism_helpers.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace
{
using namespace ATV;

struct BondFeneNM : testing::Test
{
    cpu::Frame f{2};
    cpu::Context ctx;
    cpu::BondFeneNM bond{{30}, {1.5}, {1}, {1}, {14}, {7}};

    void SetUp() override
    {
        f.box = cpu::Box::cubic(12);
        f.rebuild_tag_index(0, 2);
        f.add_bond(0, 1, 0);
        for (int i = 0; i < 2; ++i)
        {
            f.span(kAtom_x)[i] = i;
            f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        bond.build({ctx, f});
    }
    void TearDown() override { bond.destroy({ctx, f}); }
};

TEST_F(BondFeneNM, ConstructorRejectsMalformedOrSingularCoefficients)
{
    EXPECT_THROW(cpu::BondFeneNM({}, {}, {}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::BondFeneNM({1}, {1}, {1}, {1}, {2}, {1, 3}), std::invalid_argument);
    EXPECT_THROW(cpu::BondFeneNM({1}, {1}, {1}, {1}, {2}, {2}), std::invalid_argument);
    EXPECT_THROW(cpu::BondFeneNM({1}, {1}, {-1}, {1}, {2}, {1}), std::invalid_argument);
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(cpu::BondFeneNM({bad}, {1}, {1}, {1}, {2}, {1}), std::invalid_argument);
        EXPECT_THROW(cpu::BondFeneNM({1}, {1}, {1}, {1}, {bad}, {1}), std::invalid_argument);
        EXPECT_THROW(cpu::BondFeneNM({1}, {1}, {1}, {1}, {2}, {bad}), std::invalid_argument);
    }
    for (double bad : {-1., 0., 1e-200, 1e200})
    {
        EXPECT_THROW(cpu::BondFeneNM({1}, {bad}, {1}, {1}, {2}, {1}), std::invalid_argument);
        EXPECT_THROW(cpu::BondFeneNM({1}, {1}, {1}, {bad}, {2}, {1}), std::invalid_argument);
    }
}

TEST_F(BondFeneNM, LaunchRetriesInvalidTypeAndAbsentPartner)
{
    for (int type : {-1, 1})
    {
        f.span(kAtom_bond_type)(0, 0) = type;
        EXPECT_THROW(bond.launch({ctx, f}), std::runtime_error);
    }
    f.span(kAtom_bond_type)(0, 0) = 0;
    const auto tag = f.span(kAtom_bond_atom)(0, 0);
    f.span(kAtom_bond_atom)(0, 0) = 123;
    EXPECT_THROW(bond.launch({ctx, f}), std::runtime_error);
    f.span(kAtom_bond_atom)(0, 0) = tag;
    bond.launch({ctx, f});
    // Exactly at the join only the spring remains, K / q = 30 / (1 - 4/9).
    EXPECT_NEAR(f.span(kAtom_fx)[0], 54, 1e-12);
}

TEST_F(BondFeneNM, LaunchRejectsInvalidAndOverstretchedLengths)
{
    for (double r : {0., 1.66, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        f.span(kAtom_x)[1] = r;
        EXPECT_THROW(bond.launch({ctx, f}), std::runtime_error);
    }
    EXPECT_EQ(f.meta.get(kEnergy), 0);
}

TEST_F(BondFeneNM, LaunchClampsBothSpringTerms)
{
    f.span(kAtom_x)[1] = 1.5;
    bond.launch({ctx, f});
    // q = 0 is replaced by 0.02 even in the derivative.
    EXPECT_NEAR(f.meta.get(kEnergyBond), -33.75 * std::log(0.02), 1e-12);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 2250);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], -3375);
}

TEST_F(BondFeneNM, LaunchTalliesUnshiftedCoreAndIndependentRequests)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 2.5, bond_style fene/nm,
    // bond_coeff 1 30 1.5 1 1 14 7. Dimer along x at r=15/16. run 0 with norm no,
    // ebond, gather_atoms f and pressure NULL virial xx times volume.
    f.span(kAtom_x)[1] = 0.9375;
    for (bool forces : {false, true})
    {
        f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
        f.meta.get(kStress).fill(0);
        f.meta.get(kEnergyBond) = 0;
        bond.launch({ctx, f, 0, 0, forces, !forces});
        EXPECT_NEAR(f.meta.get(kEnergyBond), 16.043242298164717, 1e-12);
        EXPECT_NEAR(f.span(kAtom_fx)[0], forces ? 32.75515481875391 : 0, 1e-12);
        EXPECT_EQ(f.span(kAtom_fx)[0], -f.span(kAtom_fx)[1]);
        EXPECT_NEAR(f.meta.get(kStress)[0], forces ? 0 : -30.70795764258179, 1e-12);
    }
}

TEST_F(BondFeneNM, LaunchCrossesCoreJoinAndSpringClamp)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 2.5, bond_style fene/nm,
    // bond_coeff 1 30 1.5 1 1 14 7. Dimer along x, run 0, thermo_modify norm no.
    // r, pe = ebond, gather_atoms f[0].x, pressure NULL virial xx times volume.
    constexpr double pins[][4] = {{0.9375, 16.043242298164717, 32.75515481875391, -30.70795764258179},
                                  {0.9999847412109375, 18.83697599359163, 53.996362093210244, -53.99553817411092},
                                  {1, 19.837799940446516, 54, -54},
                                  {1.0000152587890625, 19.83862393140092, 54.002142396347665, -54.00296640364741},
                                  {1.48, 122.54725983804241, 1676.1744966443305, -2480.7382550336097},
                                  {1.49, 132.03077643319992, 2235.0000000000005, -3330.1500000000015},
                                  {1.5, 132.03077643319992, 2250, -3375},
                                  {1.55, 132.03077643319992, 2324.9999999999995, -3603.749999999999},
                                  {1.64, 132.03077643319992, 2459.9999999999995, -4034.3999999999987}};
    for (const auto& [r, energy, fx, xx] : pins)
    {
        SCOPED_TRACE(r);
        // Preserve the reference separation even when atom columns store floats.
        f.span(kAtom_x)[1] = static_cast<StorageReal>(r);
        f.span(kAtom_x)[0] = static_cast<StorageReal>(f.span(kAtom_x)[1] - r);
        f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
        f.meta.get(kStress).fill(0);
        f.meta.get(kEnergy) = f.meta.get(kEnergyBond) = 0;
        bond.launch({ctx, f});
        EXPECT_NEAR(f.meta.get(kEnergy), energy, 1e-8 * energy);
        EXPECT_NEAR(f.meta.get(kEnergyBond), energy, 1e-8 * energy);
        EXPECT_EQ(f.meta.get(kEnergyPair), 0);
        EXPECT_NEAR(f.span(kAtom_fx)[0], fx, 1e-8 * fx);
        EXPECT_NEAR(f.span(kAtom_fx)[1], -fx, 1e-8 * fx);
        for (int i = 0; i < 2; ++i)
        {
            EXPECT_EQ(f.span(kAtom_fy)[i], 0);
            EXPECT_EQ(f.span(kAtom_fz)[i], 0);
        }
        EXPECT_NEAR(f.meta.get(kStress)[0], xx, 1e-8 * std::abs(xx));
        for (int k = 1; k < 6; ++k)
            EXPECT_EQ(f.meta.get(kStress)[k], 0);
    }
}

TEST_F(BondFeneNM, LaunchRetainsAdjacentRealExponentsInEitherOrder)
{
    // x = 2, n,m -> 2. The divided difference tends to x² log(x).
    // At r=1 the spring contributes -2 log(3/4) and g=-4/3.
    const double next = std::nextafter(2., 3.);
    for (bool reverse : {false, true})
    {
        cpu::BondFeneNM term{{1}, {2}, {1}, {2}, {reverse ? next : 2.}, {reverse ? 2. : next}};
        term.build({ctx, f});
        f.meta.get(kEnergy) = 0;
        f.span(kAtom_fx)[0] = 0;
        term.launch({ctx, f});
        EXPECT_NEAR(f.meta.get(kEnergy), -2 * std::log(0.75) + 4 * (2 * std::log(2.) - 1), 1e-12);
        EXPECT_NEAR(f.span(kAtom_fx)[0], 4. / 3 - 16 * std::log(2.), 1e-12);
        term.destroy({ctx, f});
    }
}

TEST_F(BondFeneNM, LaunchOmitsDisabledCoreAtSmallExtension)
{
    // With r/R0=1e-10, -K R0² log(1-r²/R0²)/2 differs from K r²/2 by less than one ulp.
    cpu::BondFeneNM term{{2}, {1e10}, {0}, {10}, {1000}, {1}};
    term.build({ctx, f});
    term.launch({ctx, f});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyBond), 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 2);
    term.destroy({ctx, f});
}

TEST_F(BondFeneNM, LaunchRejectsOverflowOfActiveCore)
{
    cpu::BondFeneNM term{{2}, {2}, {1}, {10}, {1000}, {1}};
    term.build({ctx, f});
    EXPECT_THROW(term.launch({ctx, f}), std::overflow_error);
    term.destroy({ctx, f});
}

TEST_F(BondFeneNM, LaunchRejectsFatalExtensionAtBoundary)
{
    cpu::BondFeneNM term{{2}, {10}, {0}, {1}, {2}, {1}};
    term.build({ctx, f});
    f.box = cpu::Box::cubic(32);
    // 1 - 121 / 100 rounds just above -0.21. Test the first fatal representable length.
    f.span(kAtom_x)[1] = std::nextafter(StorageReal{11}, StorageReal{12});
    EXPECT_THROW(term.launch({ctx, f}), std::runtime_error);
    term.destroy({ctx, f});
}

TEST_F(BondFeneNM, LaunchIsReproduciblePerThreadCount)
{
    auto chain = atv_test::potentials::jittered_chain(8193, 1., 21.);
    atv_test::potentials::expect_launch_bit_reproducible(
        [] { return cpu::BondFeneNM({2}, {4}, {1}, {1.1}, {9.5}, {4.25}); }, chain, ctx);
}
} // namespace
