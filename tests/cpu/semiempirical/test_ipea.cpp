/// @file tests/cpu/semiempirical/test_ipea.cpp
/// @brief Unit tests of `cpu::semiempirical::IPEA` (cpu/semiempirical/ipea.h):
///        the unsupported-element refusal, SCC convergence,
///        the VIP/VEA switches and the analytic forces of `launch()`.
///        Table pins in basis_data/test_ipea_tables.cpp.

#include <array>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/ipea.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(IPEA, BuildRejectsUnsupportedElement)
{
    IPEA ipea;
    auto f = qm::make_fluorine_atom();
    cpu::Context ctx;
    try
    {
        ipea.build({ctx, f});
        FAIL() << "expected throw for unsupported Z";
    }
    catch (const std::runtime_error& e)
    {
        const std::string message(e.what());
        EXPECT_NE(message.find("unsupported element"), std::string::npos);
        EXPECT_NE(message.find("H/C/N/O"), std::string::npos);
    }
}

TEST(IPEA, ConstructorRejectsNonpositiveMultiplicity) { EXPECT_THROW(IPEA(0, 0), std::invalid_argument); }

TEST(IPEA, BuildChecksValenceParityAndCapacityBeforeNarrowing)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    EXPECT_THROW(IPEA(0, 2).build({ctx, f}), std::runtime_error);
    EXPECT_THROW(IPEA(std::numeric_limits<int>::min()).build({ctx, f}), std::runtime_error);
    EXPECT_THROW(IPEA(std::numeric_limits<int>::max()).build({ctx, f}), std::runtime_error);
}

TEST(IPEA, SetComputeVipValidatesOneElectronSpinChanges)
{
    IPEA method(0, 2);
    method.set_compute_vip(true);
    EXPECT_EQ(method.vip_multiplicity(), 1);
    EXPECT_THROW(method.set_compute_vip(true, 0), std::invalid_argument);
    EXPECT_THROW(method.set_compute_vip(false, 3), std::invalid_argument);
    EXPECT_EQ(method.vip_multiplicity(), 1);
    method.set_compute_vip(false);
    EXPECT_FALSE(method.vip_multiplicity());
    EXPECT_FALSE(method.compute_vip());
}

TEST(IPEA, LaunchRejectsInfeasibleAttachmentAfterBuild)
{
    // H has two spatial orbitals. A three-electron doublet cannot add a third alpha.
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 1;
    cpu::Context ctx;
    IPEA method(-2, 2);
    method.build({ctx, f});
    method.set_compute_vea(true, 3);
    EXPECT_THROW(method.launch({ctx, f, 0, 0}), std::runtime_error);
    EXPECT_TRUE(std::isnan(method.last_vea()));
}

TEST(IPEA, CopyRetainsIndependentDaughterSettingsAndWorkspace)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 1;
    IPEA method(-2, 2);
    method.build({ctx, f});
    method.set_compute_vea(true);
    IPEA copy(method);
    method.set_compute_vea(false);
    EXPECT_FALSE(method.compute_vea());
    EXPECT_EQ(copy.vea_multiplicity(), 1);

    // A four-electron triplet exceeds H's two orbitals. This check needs
    // the copied basis and runs before either SCC solve.
    copy.set_compute_vea(true, 3);
    EXPECT_FALSE(method.vea_multiplicity());
    try
    {
        copy.launch({ctx, f, 0, 0});
        FAIL() << "expected orbital capacity error";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_STREQ(e.what(), "IPEA: spin population exceeds orbital capacity");
    }
    EXPECT_TRUE(std::isnan(copy.last_vea()));
    EXPECT_TRUE(std::isnan(copy.last_vip()));
    EXPECT_TRUE(std::isnan(method.last_vea()));
}

TEST(IPEA, CopyUsesBuiltWorkspaceForWaterCationAffinity)
{
    auto frame = qm::make_water();
    cpu::Context ctx;
    IPEA source(1, 2);
    source.set_compute_vea(true);
    source.build({ctx, frame});
    IPEA copy(source);
    source.set_compute_vea(false);
    // Launch directly so a rebuild cannot hide a missing workspace in the copy.
    copy.launch({ctx, frame, 0, 0});
    EXPECT_FALSE(source.compute_vea());
    EXPECT_TRUE(std::isnan(source.last_vea()));
    EXPECT_EQ(copy.vea_multiplicity(), 1);
    EXPECT_TRUE(std::isfinite(copy.last_vea()));
    EXPECT_TRUE(std::isnan(copy.last_vip()));
}

TEST(IPEA, CalcEnergyMatchesMethaneRedox)
{
    // tblite 0.8.0 IPEA1-xTB singlepoint, 300 K, accuracy 0.01, Q=0,+1,-1
    // with uhf=0,1,1. Methane H coordinates are ±0.629118 Å on each axis.
    // Both vertical gaps subtract the 4.84550412446845 eV calibration once.
    auto frame = qm::make_ch4();
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        for (int i = 1; i < frame.nlocal(); ++i)
            frame.span(key)[i] = std::copysign(0.629118, frame.span(key)[i]);
    }
    IPEA neutral;
    neutral.set_compute_vip(true);
    neutral.set_compute_vea(true);
    neutral.calc_energy(frame);
    EXPECT_NEAR(neutral.last_energy(), -127.09010863132106, 1e-4);
    EXPECT_NEAR(neutral.last_vip(), 13.009543935492529, 1e-4);
    EXPECT_NEAR(neutral.last_vea(), -1.4559509721342274, 1e-4);
    IPEA cation(1, 2);
    cation.calc_energy(frame);
    EXPECT_NEAR(cation.last_energy(), -109.23506057136008, 1e-4);
}

TEST(IPEA, CalcForcesMatchesAllylSpinStatesAndVerticalGaps)
{
    // tblite 0.8.0 IPEA1-xTB singlepoint, uhf=M-1, no spin polarization,
    // accuracy 0.01, 250 iterations, kT=300*3.166808578545117e-6 Eh.
    // Rows by (charge, M): E [eV], eight charges [e], -gradient [eV/Å]
    // with 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
    constexpr int states[][2] = {{0, 2}, {1, 1}, {-1, 1}, {1, 3}, {-1, 3}};
    constexpr double xyz[][3] = {
        {-1.215, -0.348, 0.012},  {0, 0.358, 0},         {1.196, -0.351, -0.009}, {-2.154, 0.193, 0.031},
        {-1.217, -1.432, -0.015}, {0.011, 1.439, 0.023}, {2.142, 0.182, -0.021},  {1.199, -1.442, 0.018}};
    const auto pins = atv_test::Reference::load<std::array<std::array<double, 33>, 5>>("ipea_allyl");
    cpu::Frame frame(8);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i < 3 ? 6 : 1;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    for (std::size_t row = 0; row < pins.size(); ++row)
    {
        SCOPED_TRACE(row);
        const auto& pin = pins[row];
        const auto [charge, spin] = states[row];
        IPEA method(charge, spin);
        method.set_convergence(2e-7);
        if (charge == 0)
        {
            method.set_compute_vip(true);
            method.set_compute_vea(true, 3);
        }
        method.calc_forces(frame);
        EXPECT_LT(method.last_scc_residual(), method.tol());
        EXPECT_NEAR(method.last_energy(), pin[0], 1e-4);
        EXPECT_EQ(frame.meta.get(kEnergy), method.last_energy());
        ASSERT_EQ(method.last_charges().size(), 8U);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            SCOPED_TRACE(i);
            EXPECT_NEAR(method.last_charges()[i], pin[1 + i], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_charge)[i], pin[1 + i], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fx)[i], pin[9 + 3 * i], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], pin[10 + 3 * i], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], pin[11 + 3 * i], 1e-3);
        }
        if (charge == 0)
        {
            // From the five free energies, subtract 0.178069 * 27.21138505 eV once.
            EXPECT_NEAR(method.last_vip(), 7.50900513874047, 1e-4);
            EXPECT_NEAR(method.last_vea(), -1.462486936428638, 1e-4);
            method.set_compute_vip(true, 3);
            method.set_compute_vea(true);
            method.calc_energy(frame);
            EXPECT_NEAR(method.last_vip(), 11.221396740364876, 1e-4);
            EXPECT_NEAR(method.last_vea(), 0.5470179887161635, 1e-4);
        }
    }
}

TEST(IPEA, LaunchConvergesSccOnWater)
{
    IPEA ipea;
    qm::expect_scc_converges_on_water(ipea);
}

TEST(IPEA, LaunchComputesVipVeaOnlyWhenRequested)
{
    {
        // Flags off: no vertical IP / EA.
        IPEA ipea;
        auto f = qm::make_water();
        cpu::Context ctx;
        ipea.set_convergence(1e-8);
        ipea.build({ctx, f});
        ipea.launch({ctx, f, 0, 0});
        EXPECT_TRUE(std::isnan(ipea.last_vip()));
        EXPECT_TRUE(std::isnan(ipea.last_vea()));
    }
    auto f = qm::make_ch4();
    cpu::Context ctx;
    IPEA ipea;
    ipea.set_compute_vip(true);
    ipea.set_compute_vea(true);
    ipea.set_convergence(1e-8);
    ipea.build({ctx, f});
    ipea.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(ipea.last_vip()));
    EXPECT_TRUE(std::isfinite(ipea.last_vea()));
    EXPECT_GT(ipea.last_vip(), 5.0);
    EXPECT_LT(ipea.last_vip(), 20.0);
    EXPECT_GT(std::fabs(ipea.last_vea()), 0.1);
    EXPECT_LT(ipea.last_scc_residual(), ipea.tol());
}

TEST(IPEA, LaunchRefreshesGeometryAndRetainsNeutralForcesAfterIonSolves)
{
    cpu::Context ctx;
    IPEA method;
    auto f = qm::make_ch4();
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    const double initial = method.last_energy();

    auto displaced = qm::make_ch4();
    displaced.span(kAtom_x)[1] += 0.01;
    auto reference = displaced;
    method.set_compute_vip(true);
    method.set_compute_vea(true);
    method.launch({ctx, displaced, 0, 1});
    IPEA fresh;
    fresh.build({ctx, reference});
    fresh.launch({ctx, reference, 0, 0});
    EXPECT_NE(initial, method.last_energy());
    EXPECT_DOUBLE_EQ(fresh.last_energy(), method.last_energy());
    for (int i = 0; i < displaced.nlocal(); ++i)
    {
        EXPECT_DOUBLE_EQ(displaced.span(kAtom_fx)[i], reference.span(kAtom_fx)[i]);
        EXPECT_DOUBLE_EQ(displaced.span(kAtom_fy)[i], reference.span(kAtom_fy)[i]);
        EXPECT_DOUBLE_EQ(displaced.span(kAtom_fz)[i], reference.span(kAtom_fz)[i]);
    }
}
