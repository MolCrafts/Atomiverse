/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis and launch validation before SCC.

#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN2, ConstructorStoresChargeAndMultiplicity)
{
    EXPECT_EQ(GFN2{}.multiplicity(), 1);
    const GFN2 method{1, 2};
    EXPECT_EQ(method.charge(), 1);
    EXPECT_EQ(method.multiplicity(), 2);
}

TEST(GFN2, ConstructorRejectsNonpositiveMultiplicity)
{
    EXPECT_THROW((GFN2{0, 0}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, std::numeric_limits<int>::min()}), std::invalid_argument);
}

TEST(GFN2, LaunchRejectsIncompatibleMultiplicityBeforeScc)
{
    cpu::Context ctx;
    auto h2 = qm::make_h2();
    auto reject = [&](int charge, int multiplicity) {
        GFN2 method{charge, multiplicity};
        method.build({ctx, h2});
        EXPECT_THROW(method.launch({ctx, h2, 0, 0}), std::invalid_argument);
    };
    reject(0, 2);  // even count, odd number of singles
    reject(-1, 3); // odd count, even number of singles
    reject(1, 4);  // more singles than electrons
    reject(-1, 4); // three alpha electrons in two orbitals
    reject(0, std::numeric_limits<int>::max());
}

TEST(GFN2, BuildAcceptsHydrogenFluoride)
{
    GFN2 method;
    cpu::Context ctx;
    auto hf = qm::make_h2();
    hf.span(kAtom_atomic_number)[1] = 9;
    EXPECT_NO_THROW(method.build({ctx, hf}));
}

TEST(GFN2, BuildRejectsUnsupportedElement)
{
    GFN2 method;
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 10;
    try
    {
        method.build({ctx, f});
        FAIL() << "expected throw for unsupported Z";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("unsupported element Z=10"), std::string::npos);
        EXPECT_NE(msg.find("H/C/N/O/F"), std::string::npos);
    }
}

TEST(GFN2, LaunchRejectsChangedBasisBeforeScc)
{
    GFN2 method;
    cpu::Context ctx;
    auto water = qm::make_water();
    auto h2 = qm::make_h2();
    method.build({ctx, water});
    EXPECT_THROW(method.launch({ctx, h2, 0, 0}), std::logic_error);
}
