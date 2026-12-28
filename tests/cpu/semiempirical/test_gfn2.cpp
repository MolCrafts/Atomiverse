/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis and launch validation before SCC, and a molecule cut by the cell faces.

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/wrapped_molecule.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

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

TEST(GFN2, LaunchOfAWrappedMoleculeEqualsTheWholeOne)
{
    atv_test::expect_wrap_changes_nothing(
        qm::make_stretched_water(),
        [](cpu::Frame& f) {
            GFN2 method;
            method.set_convergence(1e-10);
            cpu::Context ctx;
            method.build({ctx, f});
            method.launch({ctx, f, 0, 0, true});
        },
        1e-7);
}
