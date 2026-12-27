/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis and launch validation before SCC.

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN2, BuildRejectsUnsupportedElement) {
    GFN2 method;
    cpu::Context ctx;
    auto f = qm::make_fluorine_atom();
    try {
        method.build({ctx, f});
        FAIL() << "expected throw for unsupported Z";
    } catch (const std::runtime_error& e) {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("unsupported element"), std::string::npos);
        EXPECT_NE(msg.find("H/C/N/O"), std::string::npos);
    }
}

TEST(GFN2, LaunchRejectsChangedBasisBeforeScc) {
    GFN2 method;
    cpu::Context ctx;
    auto water = qm::make_water();
    auto h2 = qm::make_h2();
    method.build({ctx, water});
    EXPECT_THROW(method.launch({ctx, h2, 0, 0}), std::logic_error);
}
