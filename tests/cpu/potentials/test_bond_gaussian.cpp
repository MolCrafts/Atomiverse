#include "atomiverse/cpu/potentials/bond_gaussian.h"
#include "force_determinism_helpers.h"

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace ATV;

namespace
{
struct BondGaussian : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{3};
    cpu::BondGaussian bond{{{0.75, {{0.75, 0.375, 1.0}, {0.3125, 0.5, 1.625}}},
                            {0.9375, {{0.25, 0.35, 0.75}, {0.625, 0.45, 1.25}, {0.125, 0.5, 1.75}}}}};

    void SetUp() override
    {
        f.box = cpu::Box::orthorhombic(12, 13, 14);
        f.rebuild_tag_index(0, 3);
        f.add_bond(0, 1, 0);
        f.add_bond(1, 2, 1);
        constexpr double xyz[][3] = {{0.25, 1.125, 2.25}, {11.5, 1.625, 1.875}, {10.625, 1.25, 2.5}};
        for (int i = 0; i < 3; ++i)
        {
            f.span(kAtom_x)[i] = xyz[i][0];
            f.span(kAtom_y)[i] = xyz[i][1];
            f.span(kAtom_z)[i] = xyz[i][2];
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        bond.build({ctx, f});
    }

    void TearDown() override { bond.destroy({ctx, f}); }
};

TEST_F(BondGaussian, LaunchImagesPeriodicBondsWithIndependentRequests)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 3, bond_style gaussian.
    // Fixture geometry and coefficients above, bond types shifted to 1,2.
    // run 0, thermo_modify norm no, pe, ebond, gather_atoms f and pressure NULL bond times volume.
    constexpr double forces[][3] = {{0.44884234947460144, -0.2992282329830676, 0.22442117473730072},
                                    {0.6875210949344945, 0.7862411377298231, -1.0361093493152265},
                                    {-1.136363444409096, -0.4870129047467554, 0.8116881745779257}};
    constexpr double virial[] = {1.3309497759639102,  0.33224395577156707, 0.5914630496376913,
                                 0.20171511691611024, -0.5419112717027095, -0.41659365283537253};
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            f.meta.get(kEnergy) = 1;
            f.meta.get(kEnergyBond) = 2;
            f.meta.get(kStress).fill(0);
            for (int i = 0; i < 3; ++i)
                f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
            bond.launch({ctx, f, 0, 0, force, stress});
            EXPECT_NEAR(f.meta.get(kEnergy), 1 - 0.38860621358496505, 1e-12);
            EXPECT_NEAR(f.meta.get(kEnergyBond), 2 - 0.38860621358496505, 1e-12);
            for (int i = 0; i < 3; ++i)
            {
                EXPECT_NEAR(f.span(kAtom_fx)[i], force ? forces[i][0] : 0, force ? 1e-12 : 0);
                EXPECT_NEAR(f.span(kAtom_fy)[i], force ? forces[i][1] : 0, force ? 1e-12 : 0);
                EXPECT_NEAR(f.span(kAtom_fz)[i], force ? forces[i][2] : 0, force ? 1e-12 : 0);
            }
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(f.meta.get(kStress)[k], stress ? virial[k] : 0, stress ? 1e-12 : 0);
        }
    }
}

TEST_F(BondGaussian, ConstructorRejectsEmptyAndUnphysicalFits)
{
    using Term = cpu::BondGaussian;
    EXPECT_THROW(Term(std::vector<Term::Row>{}), std::invalid_argument);
    EXPECT_THROW(Term({{1., {}}}), std::invalid_argument);
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(Term({{bad, {{1., 1., 1.}}}}), std::invalid_argument);
        EXPECT_THROW(Term({{1., {{bad, 1., 1.}}}}), std::invalid_argument);
        EXPECT_THROW(Term({{1., {{1., bad, 1.}}}}), std::invalid_argument);
        EXPECT_THROW(Term({{1., {{1., 1., bad}}}}), std::invalid_argument);
    }
}

TEST_F(BondGaussian, LaunchRetriesAfterInvalidRebind)
{
    bond.launch({ctx, f, 0, 0});
    cpu::Frame other = f;
    for (int type : {-1, 2})
    {
        other.span(kAtom_bond_type)(1, 0) = type;
        EXPECT_THROW(bond.launch({ctx, other, 0, 1}), std::runtime_error);
        EXPECT_EQ(other.meta.get(kEnergyBond), f.meta.get(kEnergyBond));
    }
    other.span(kAtom_bond_type)(1, 0) = 1;
    bond.launch({ctx, other, 0, 2});
    EXPECT_NEAR(other.meta.get(kEnergyBond), 2 * -0.38860621358496505, 1e-12);
}

TEST_F(BondGaussian, LaunchIsReproduciblePerThreadCount)
{
    auto chain = atv_test::potentials::jittered_chain(8193, 1., 21.);
    chain.add_bond(8192, 0, 0);
    atv_test::potentials::expect_launch_bit_reproducible([&] { return cpu::BondGaussian(bond.rows()); }, chain, ctx);
}
} // namespace
