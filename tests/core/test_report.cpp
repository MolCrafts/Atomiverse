/// @file tests/core/test_report.cpp
/// @brief Unit tests of core/report.h: `report::Table::to_string` and
///        `report::Csv` (rows routed to the logger's metrics file sink).
///
/// `Csv.RowWritesThroughMetricsFileSink` calls `log_init` (global logger
/// state) and writes `atv_test_metrics.csv` in the working directory.

#include <cstdio>
#include <fstream>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/core/log.h"
#include "atomiverse/core/report.h"
#include "atomiverse/cpu/driver/step_timing.h"

using namespace ATV;
using cpu::md::StepTiming;

TEST(Table, ToStringRendersTitleHeadersAndRows) {
    report::Table t("My Title", {{"Section", 8, report::Align::Left}, {"avg"}});
    t.row({"Pair", "1.234"});
    const std::string s = t.to_string();
    EXPECT_NE(s.find("My Title"), std::string::npos);
    EXPECT_NE(s.find("Section"), std::string::npos);
    EXPECT_NE(s.find("Pair"), std::string::npos);
    EXPECT_NE(s.find("1.234"), std::string::npos);
}

TEST(Csv, RowWritesThroughMetricsFileSink) {
    const std::string path = "atv_test_metrics.csv";
    std::remove(path.c_str());
    LogConfig lc;
    lc.metrics_file = path;
    log_init(lc); // rank 0 default -> metrics sink active

    {
        report::Csv csv(StepTiming::csv_header());
        csv.row(
            "stage1,1,10,0.5,100,100,100,0.4,0.05,0.05,0,0,0,80,10,10,0,0,0");
    }
    metrics_logger().flush();

    std::ifstream in(path);
    ASSERT_TRUE(in.good());
    std::string header, row;
    std::getline(in, header);
    std::getline(in, row);
    EXPECT_EQ(header, StepTiming::csv_header());
    EXPECT_EQ(row.rfind("stage1,1,10,", 0), 0u); // starts with
    std::remove(path.c_str());
}
