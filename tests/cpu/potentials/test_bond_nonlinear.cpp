#include "atomiverse/cpu/potentials/bond_nonlinear.h"

#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#endif

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace ATV;

namespace
{
struct BondNonlinear : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{2};
    cpu::BondNonlinear bond{{3.5}, {1.25}, {0.75}};

    void SetUp() override
    {
        ctx.units = units::UnitSystem::lj();
        f.box = cpu::Box::orthorhombic(12, 13, 14);
        f.rebuild_tag_index(0, 2);
        f.add_bond(0, 1, 0);
        for (int i = 0; i < 2; ++i)
        {
            f.span(kAtom_x)[i] = 3 + i;
            f.span(kAtom_y)[i] = 4;
            f.span(kAtom_z)[i] = 5;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        bond.build({ctx, f});
    }

    void TearDown() override { bond.destroy({ctx, f}); }
};

TEST_F(BondNonlinear, DeclareGhostsCoversPartnerReadsAndForceReturns)
{
    GhostContract contract;
    contract.declare(bond.declare_ghosts());
    for (const auto& field : base_fields::kEngine)
    {
        const auto* declared = contract.find(field.name);
        ASSERT_NE(declared, nullptr) << field.name;
        EXPECT_EQ(declared->access, field.access);
        EXPECT_EQ(declared->freshness, field.freshness);
    }
}

TEST_F(BondNonlinear, LaunchHonorsIndependentForceAndStressRequests)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 3, bond_style nonlinear,
    // bond_coeff 1 3.5 1.25 0.75, fixture geometry, thermo_modify norm no, run 0.
    // pe = ebond = 0.4375, fx = ±3.9375, pressure NULL bond xx * vol = 3.9375.
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            f.meta.get(kEnergy) = 1;
            f.meta.get(kEnergyBond) = 2;
            f.meta.get(kStress).fill(0);
            f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
            bond.launch({ctx, f, 0, 0, force, stress});
            EXPECT_EQ(f.meta.get(kEnergy), 1.4375);
            EXPECT_EQ(f.meta.get(kEnergyBond), 2.4375);
            EXPECT_EQ(f.span(kAtom_fx)[0], force ? -3.9375 : 0);
            EXPECT_EQ(f.span(kAtom_fx)[1], force ? 3.9375 : 0);
            EXPECT_EQ(f.meta.get(kStress)[0], stress ? 3.9375 : 0);
        }
    }
}

TEST_F(BondNonlinear, LaunchAccumulatesSharedEndpointsAcrossBatchesAndTail)
{
    // Superpose the unit-distance dimer above. Doubling epsilon doubles
    // U, force and virial. The shared partner lies across the periodic face.
    constexpr int count = 81;
    cpu::Frame star(count + 1);
    star.box = cpu::Box::cubic(12);
    star.rebuild_tag_index(0, count + 1);
    for (int i = 0; i <= count; ++i)
    {
        star.span(kAtom_x)[i] = i == count ? 0.5 : 11.5;
        star.span(kAtom_y)[i] = star.span(kAtom_z)[i] = 4;
        star.span(kAtom_fx)[i] = 0;
        if (i < count)
            star.add_bond(i, count, i % 2);
    }
    cpu::BondNonlinear springs({3.5, 7}, {1.25, 1.25}, {0.75, 0.75});
    springs.build({ctx, star});
    springs.launch({ctx, star, 0, 0});
    constexpr int weight = count + count / 2;
    EXPECT_EQ(star.meta.get(kEnergyBond), weight * 0.4375);
    EXPECT_EQ(star.meta.get(kStress)[0], weight * 3.9375);
    EXPECT_EQ(star.span(kAtom_fx)[count], weight * 3.9375);
    for (int i = 0; i < count; ++i)
        EXPECT_EQ(star.span(kAtom_fx)[i], -(1 + i % 2) * 3.9375);
    star.span(kAtom_x)[71] = 10.5;
    EXPECT_THROW(springs.launch({ctx, star, 0, 0}), std::runtime_error);
    springs.destroy({ctx, star});
}

TEST_F(BondNonlinear, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::BondNonlinear({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::BondNonlinear({1}, {1, 2}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::BondNonlinear({1}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::BondNonlinear({1}, {-1}, {1}), std::invalid_argument);
    for (double bad : {0., -1., 1e-200, 1e200})
        EXPECT_THROW(cpu::BondNonlinear({1}, {1}, {bad}), std::invalid_argument);
    for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(cpu::BondNonlinear({bad}, {1}, {1}), std::invalid_argument);
        EXPECT_THROW(cpu::BondNonlinear({1}, {bad}, {1}), std::invalid_argument);
        EXPECT_THROW(cpu::BondNonlinear({1}, {1}, {bad}), std::invalid_argument);
    }
}

TEST_F(BondNonlinear, LaunchRetriesInvalidTopologyWithoutRevisionChange)
{
    for (int type : {-1, 1})
    {
        f.span(kAtom_bond_type)(0, 0) = type;
        EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
    }
    f.span(kAtom_bond_type)(0, 0) = 0;
    auto partners = f.span(kAtom_bond_atom);
    const auto partner = partners(0, 0);
    partners(0, 0) = 99;
    EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
    EXPECT_EQ(f.meta.get(kEnergyBond), 0);
    partners(0, 0) = partner;
    bond.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergyBond), 0.4375);
}

TEST_F(BondNonlinear, LaunchRejectsCoincidencePolesAndNonfiniteDistances)
{
    for (double r : {0., 0.5, 2., std::numeric_limits<double>::quiet_NaN()})
    {
        f.span(kAtom_x)[1] = static_cast<StorageReal>(3 + r);
        EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
    }
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    f.span(kAtom_x)[1] = 4.25;
    bond.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergyBond), 0);
}

TEST_F(BondNonlinear, LaunchKeepsExactEquilibriumForTinyExtensionLimits)
{
    // At r = r0 > 0 both U and its derivative vanish for any positive limit.
    cpu::BondNonlinear tiny({1}, {1}, {1e-155});
    tiny.build({ctx, f});
    tiny.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergyBond), 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    tiny.destroy({ctx, f});
}

TEST_F(BondNonlinear, LaunchRechecksCandidatesAfterTeardown)
{
    bond.launch({ctx, f, 0, 0});
    bond.destroy({ctx, f});
    f.meta.get(kEnergyBond) = 0;
    bond.build({ctx, f});
    f.span(kAtom_bond_atom)(0, 0) = 99;
    EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
    f.span(kAtom_bond_atom)(0, 0) = 1;
    bond.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergyBond), 0.4375);
    bond.destroy({ctx, f});
    f.span(kAtom_bond_type)(0, 0) = 1;
    bond.build({ctx, f});
    EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
    f.span(kAtom_bond_type)(0, 0) = 0;
    bond.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergyBond), 0.875);
    bond.destroy({ctx, f});
    // Removing a bond changes only the count. The old slot still holds a valid tuple.
    f.span(kAtom_num_bond)[0] = 0;
    bond.build({ctx, f});
    bond.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergyBond), 0.875);
}

TEST_F(BondNonlinear, LaunchResolvesBothSidesOfEachPole)
{
    // LAMMPS 22 Jul 2025 Update 4, same dimer deck as above. Columns are
    // r, pe = ebond, atom 1 fx, pressure NULL bond xx times volume.
    constexpr double samples[][4] = {
        {1.25, 0.0, 0.0, 0.0},
        {1, 0.4375, -3.9375, 3.9375},
        {1.5, 0.4375, 3.9375, -5.90625},
        {0.5000152587890625, 86013.37500890106, -5637144575.416655, 2818658303.7083187},
        {1.9999847412109375, 86013.37500890106, 5637144575.416656, -11274203134.83332},
        {0.4999847412109375, -86018.62500890087, -5637144575.416678, 2818486271.708348},
        {2.0000152587890625, -86018.62500890087, 5637144575.416679, -11274375166.83335},
    };
    for (const auto& [r, energy, fx, xx] : samples)
    {
        f.span(kAtom_x)[1] = static_cast<StorageReal>(3 + r);
        f.meta.get(kEnergy) = f.meta.get(kEnergyBond) = 0;
        f.meta.get(kStress).fill(0);
        f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
        bond.launch({ctx, f, 0, 0});
        EXPECT_NEAR(f.meta.get(kEnergy), energy, 1e-8 * std::abs(energy));
        EXPECT_NEAR(f.meta.get(kEnergyBond), energy, 1e-8 * std::abs(energy));
        EXPECT_NEAR(f.span(kAtom_fx)[0], fx, 1e-8 * std::abs(fx));
        EXPECT_NEAR(f.span(kAtom_fx)[1], -fx, 1e-8 * std::abs(fx));
        EXPECT_NEAR(f.meta.get(kStress)[0], xx, 1e-8 * std::abs(xx));
        for (int k = 1; k < 6; ++k)
            EXPECT_EQ(f.meta.get(kStress)[k], 0);
        for (int i = 0; i < 2; ++i)
        {
            EXPECT_EQ(f.span(kAtom_fy)[i], 0);
            EXPECT_EQ(f.span(kAtom_fz)[i], 0);
        }
    }
}

#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)
TEST_F(BondNonlinear, RunAddsPeriodicMixedTypesToPairForces)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, bond_style nonlinear, coefficients below.
    // pair_style zero 3 or lj/cut 2.5, special_bonds lj/coul 1 1 1, thermo_modify norm no.
    // run 0 pe, ebond, gather_atoms f by tag, pressure NULL virial times volume.
    constexpr double xyz[][3] = {{0.25, 1.125, 2.25}, {11.5, 1.625, 1.875}, {10.875, 1.375, 2.375}};
    constexpr double forces[][9] = {
        {-4.3986153291103856, 2.9324102194069237, -2.1993076645551928, 12.20994791846286, 0.19212281633406558,
         -4.049758406926786, -7.811332589352473, -3.1245330357409893, 6.249066071481979},
        {22.549081810039183, -15.81860496316402, 12.2323367332189, 275.36721387556685, 135.92818374517194,
         -251.71472827554294, -297.91629568560603, -120.10957878200792, 239.48239154232405}};
    constexpr double virial[][6] = {{1.5831213715125063, -0.6850718507682145, 2.299792661532792, 4.152140811893311,
                                     -5.5551470430926315, -0.46261268559289825},
                                    {203.10949616103295, 37.936697177083964, 124.32832204611911, 63.20453301638185,
                                     -140.50224216403825, -65.9867662521905}};
    constexpr double energy[] = {2.022268274233205, 23.878227451698862};
    cpu::BondNonlinear stretch{{2, 3.5}, {0.75, 1.25}, {0.5, 0.75}};
    for (int lj : {0, 1})
    {
        cpu::Evaluate driver;
        driver.set_units("lj");
        driver.set_evaluator_ref(stretch);
        if (lj)
        {
            driver.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
            cpu::PairLJCut pair(1, 1, 2.5);
            pair.set_energy_shift(false);
            driver.set_evaluator(std::move(pair));
        }
        for (int offset : {0, 0, 2})
        {
            cpu::Frame chain(3);
            chain.box = f.box;
            for (int i = 0; i < 3; ++i)
            {
                const int tag = (offset + i) % 3;
                chain.span(kAtom_tag)[i] = tag;
                chain.span(kAtom_type)[i] = 0;
                chain.span(kAtom_mass)[i] = 1;
                chain.span(kAtom_x)[i] = xyz[tag][0];
                chain.span(kAtom_y)[i] = xyz[tag][1];
                chain.span(kAtom_z)[i] = xyz[tag][2];
            }
            chain.rebuild_tag_index(0, 3);
            chain.add_bond(0, 1, 0);
            chain.add_bond(1, 2, 1);
            driver.run(chain);
            EXPECT_NEAR(chain.meta.get(kEnergy), energy[lj], 1e-8 * energy[lj]);
            EXPECT_NEAR(chain.meta.get(kEnergyBond), energy[0], 1e-8 * energy[0]);
            for (int i = 0; i < 3; ++i)
            {
                int k = 3 * static_cast<int>(chain.span(kAtom_tag)[i]);
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                {
                    const double ref = forces[lj][k++];
                    EXPECT_NEAR(chain.span(key)[i], ref, 1e-8 * std::abs(ref));
                }
            }
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(chain.meta.get(kStress)[k], virial[lj][k], 1e-8 * std::abs(virial[lj][k]));
        }
    }
}
#endif
} // namespace
