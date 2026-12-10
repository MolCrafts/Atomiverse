/// @file tests/core/test_binding.cpp
/// @brief Unit tests of core/binding.h: the free function `phase_kind_name`
///        that names a `PhaseKind`.

#include <gtest/gtest.h>

#include "atomiverse/core/binding.h"

using namespace ATV;

TEST(Binding, PhaseKindNameNamesScf) {
    EXPECT_STREQ(phase_kind_name(PhaseKind::SCF), "SCF");
}
