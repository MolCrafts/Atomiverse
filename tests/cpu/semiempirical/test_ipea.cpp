/// @file tests/cpu/semiempirical/test_ipea.cpp
/// @brief Unit tests of `cpu::semiempirical::IPEA` (cpu/semiempirical/ipea.h):
///        the unsupported-element refusal, SCC convergence,
///        the VIP/VEA switches and the analytic forces of `launch()`.
///        Table pins in basis_data/test_ipea_tables.cpp.

#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/ipea.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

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
