/// @file tests/cpu/semiempirical/test_semiempirical.cpp
/// @brief Unit tests of the standalone entries and last results of
///        `cpu::Semiempirical` (src/cpu/semiempirical/semiempirical.cpp).
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

namespace qm = atv_test::semiempirical;
using namespace ATV;
using cpu::semiempirical::GFN0;
using cpu::semiempirical::GFN2;

TEST(Semiempirical, RunKeepsForcesAndOverwritesEnergy)
{
    auto frame = qm::make_water();
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 3; ++i)
            frame.span(key)[i] = 7;
    }
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) = 42;
    GFN0 method;
    method.calc_energy(frame);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), method.last_energy());
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyElectronic), method.last_energy());
    ASSERT_EQ(method.last_charges().size(), 3u);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_DOUBLE_EQ(frame.span(kAtom_charge)[i], method.last_charges()[i]);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_EQ(frame.span(key)[i], 7);
    }
}

TEST(Semiempirical, ForcesOverwritesTheSameOnRepetition)
{
    auto frame = qm::make_stretched_water();
    GFN2 method;
    method.calc_forces(frame);
    const double energy = frame.meta.get(kEnergy);
    const double pull = frame.span(kAtom_fx)[1];
    EXPECT_GT(std::fabs(pull), 1e-3);
    method.calc_forces(frame);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), energy);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], pull);
}

TEST(Semiempirical, LastEnergyUsesFrameUnits)
{
    auto metal = qm::make_water();
    units::annotate(metal, "metal");
    auto real = units::convert(metal, "real");
    GFN0 method;
    method.calc_energy(metal);
    const double ev = method.last_energy();
    method.calc_energy(real);
    EXPECT_DOUBLE_EQ(real.meta.get(kEnergy), method.last_energy());
    EXPECT_NEAR(method.last_energy() / ev, 23.0605478, 1e-6); // kcal/mol per eV
}

TEST(Semiempirical, CalcEnergyReturnsHartreeAndLeavesConstFrame)
{
    auto real = qm::make_water();
    units::annotate(real, "metal");
    real = units::convert(real, "real");
    real.meta.get(kEnergy) = 42;
    GFN0 single_pass;
    const auto energy = single_pass.calc_energy(std::as_const(real));
    EXPECT_EQ(real.meta.get(kEnergy), 42);
    EXPECT_TRUE(energy.converged);
    EXPECT_EQ(energy.iterations, 0);
    EXPECT_NEAR(energy.energy_ha * 627.5094740631, single_pass.last_energy(), 1e-6); // kcal/mol per Hartree
    GFN2 iterative;
    const auto converged = iterative.calc_energy(real);
    EXPECT_TRUE(converged.converged);
    EXPECT_GT(converged.iterations, 1);
    EXPECT_EQ(converged.iterations, iterative.last_scc_iterations());
}

TEST(Semiempirical, FailedRunLeavesFrameAndDropsLastResults)
{
    auto frame = qm::make_water();
    GFN2 method;
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_TRUE(method.last_charges().empty());
    method.calc_energy(frame);
    const double energy = frame.meta.get(kEnergy);
    method.set_max_iter(1);
    EXPECT_THROW(method.calc_energy(frame), std::runtime_error);
    EXPECT_EQ(frame.meta.get(kEnergy), energy);
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_TRUE(method.last_charges().empty());
}
