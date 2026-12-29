/// @file tests/core/test_report.cpp
/// @brief Unit tests of core/report.h: `report::Table::to_string`.

#include <string>

#include <gtest/gtest.h>

#include "atomiverse/core/report.h"

using namespace ATV;

TEST(Table, ToStringRendersTitleHeadersAndRows)
{
    report::Table t("My Title", {{"Section", 8, report::Align::Left}, {"avg"}});
    t.row({"Pair", "1.234"});
    const std::string s = t.to_string();
    EXPECT_NE(s.find("My Title"), std::string::npos);
    EXPECT_NE(s.find("Section"), std::string::npos);
    EXPECT_NE(s.find("Pair"), std::string::npos);
    EXPECT_NE(s.find("1.234"), std::string::npos);
}
