/// @file tests/benchmarks/perf/core/test_compare.cpp
/// @brief Unit tests of benchmarks/perf/core/compare.h.
#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "compare.h"

using namespace atv_perf;

namespace
{
/// A result document with one CPU case and these sample times.
std::string document(const std::vector<double>& seconds, const std::string& status = "ok",
                     const std::string& timing = "off", const std::string& build = "Release", int size = 32)
{
    std::string samples;
    for (const double s : seconds)
    {
        samples += (samples.empty() ? "" : ",") + std::string("{\"seconds\":") + std::to_string(s) +
                   R"(,"units":1,"unit":"step","start_unix_s":0,"end_unix_s":1})";
    }
    return R"([{"schema":"atomiverse.perf-result/2","case":{"id":"component.x-cpu","variant":"default","backend":"cpu",)"
           R"("scope":"kernel","summary":"x","params":{"size":)" +
           std::to_string(size) +
           R"(,"steps":1,"warmup":1,"repeats":5,"threads":1,"options":{}},"threshold":0.03,"floor_seconds":1e-5},)"
           R"("timed":{"type":"component","name":"x","host":"md"},"status":")" +
           status + R"(","reason":null,"timing":")" + timing + R"(","profiled":false,"samples":[)" + samples +
           R"(],"gpu_clocks":[],"checks":[{"name":"c"}],"device":null,"host":{"cpu_model":"m"},)"
           R"("build":{"cuda_prec_mode":null,"real_storage":"double","real_work":"double","build_type":")" +
           build + R"("}}])";
}

const std::vector<double> kBase{1.00, 1.01, 0.99, 1.00, 1.02, 0.98};
const std::vector<double> kSlow{1.20, 1.21, 1.19, 1.20, 1.22, 1.18};
} // namespace

TEST(Compare, MedianOfOddAndEvenCounts)
{
    EXPECT_DOUBLE_EQ(median({3, 1, 2}), 2);
    EXPECT_DOUBLE_EQ(median({4, 1, 2, 3}), 2.5);
    EXPECT_THROW(median({}), std::invalid_argument);
}

TEST(Compare, RatioIntervalHoldsTheRatioAndRepeats)
{
    const Interval a = ratio_interval(kBase, kSlow);
    const Interval b = ratio_interval(kBase, kSlow);
    EXPECT_LE(a.low, 1.2);
    EXPECT_GE(a.high, 1.2);
    EXPECT_GT(a.low, 1.1);
    EXPECT_DOUBLE_EQ(a.low, b.low);
    EXPECT_DOUBLE_EQ(a.high, b.high);
}

TEST(Compare, JudgeUsesThresholdAndNoiseFloor)
{
    EXPECT_EQ(judge({1.05, 1.10}, 0.03, 1.0, 0.1), Verdict::regressed);
    EXPECT_EQ(judge({0.90, 0.95}, 0.03, 1.0, 0.1), Verdict::improved);
    EXPECT_EQ(judge({0.99, 1.01}, 0.03, 1.0, 0.1), Verdict::unchanged);
    EXPECT_EQ(judge({0.99, 1.10}, 0.03, 1.0, 0.1), Verdict::inconclusive);
    EXPECT_EQ(judge({1.05, 1.10}, 0.03, 0.01, 0.1), Verdict::inconclusive);
}

TEST(Compare, SlowerSamplesAreARegression)
{
    const auto rows = compare({document(kBase)}, {document(kSlow)});
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].verdict, Verdict::regressed);
    const Change change = rows[0].change.value_or(Change{});
    EXPECT_DOUBLE_EQ(change.before_s, 1.0);
    EXPECT_DOUBLE_EQ(change.after_s, 1.2);
    EXPECT_NE(table(rows).find("regressed"), std::string::npos);
}

TEST(Compare, DocumentsOfOneSidePoolTheirSamples)
{
    const std::vector<double> half{1.0, 1.0, 1.0};
    EXPECT_EQ(compare({document(half)}, {document(half)})[0].verdict, Verdict::ineligible);
    EXPECT_EQ(compare({document(half), document(half)}, {document(half), document(half)})[0].verdict,
              Verdict::unchanged);
}

TEST(Compare, WrongInstrumentedOrDifferentlyBuiltResultsGetNoRatio)
{
    for (const auto& after :
         {document(kSlow, "wrong_answer"), document(kSlow, "ok", "scopes"), document(kSlow, "ok", "off", "Debug")})
    {
        const auto rows = compare({document(kBase)}, {after});
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_EQ(rows[0].verdict, Verdict::ineligible);
        EXPECT_FALSE(rows[0].change.has_value());
        EXPECT_FALSE(rows[0].reason.empty());
    }
}

TEST(Compare, RejectsUnpairedResultsAndOtherDocuments)
{
    EXPECT_THROW(compare({document(kBase)}, {document(kBase, "ok", "off", "Release", 16)}), std::invalid_argument);
    EXPECT_THROW(compare({"{}"}, {document(kBase)}), std::invalid_argument);
    EXPECT_THROW(compare({"not json"}, {document(kBase)}), std::invalid_argument);
}
