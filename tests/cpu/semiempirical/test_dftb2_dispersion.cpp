/// @file tests/cpu/semiempirical/test_dftb2_dispersion.cpp
/// @brief Unit tests of the D3 term of DFTB2 (src/cpu/semiempirical/dftb2_dispersion.cpp).

#include <optional>

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, SetDispersionTakesEffectOnAPreparedMethod)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster};
    d.build({ctx, f});
    d.launch({ctx, f, 0, 0});
    EXPECT_EQ(d.last_e_disp(), 0);
    d.set_dispersion(DftbD3{.three_body = true});
    d.launch({ctx, f, 0, 0});
    const double three_body = d.last_e_disp();
    EXPECT_NE(three_body, 0);
    d.set_dispersion(DftbD3{});
    d.launch({ctx, f, 0, 0});
    EXPECT_NE(d.last_e_disp(), three_body);
    d.set_dispersion(std::nullopt);
    d.launch({ctx, f, 0, 0});
    EXPECT_EQ(d.last_e_disp(), 0);
}
