/// @file benchmarks/perf/core/compare.h
/// @brief Verdicts between two sets of atv_perf results: `atv_perf compare`
///        and `atv_perf ab`.
///
/// Results pair by case, variant and parameters. A pair gets a ratio only when
/// both sides are correct, uninstrumented and measured alike; the verdict comes
/// from a bootstrap interval of the ratio of the medians, the threshold and
/// noise floor from the case.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace atv_perf
{

/// @brief Outcome of one pair.
enum class Verdict
{
    regressed,    ///< slower by more than the threshold, interval included
    improved,     ///< faster by more than the threshold, interval included
    unchanged,    ///< the interval lies within the threshold
    inconclusive, ///< anything else: take more samples
    ineligible    ///< the two sides may not be compared; the reason says why
};
const char* to_string(Verdict v);

/// @brief A 95 % interval.
struct Interval
{
    double low = 0;
    double high = 0;
};

/// @brief Median of @p values. @throws std::invalid_argument when empty.
double median(std::vector<double> values);
/// @brief Bootstrap 95 % interval of median(after) / median(before), the same
///        for the same samples (fixed seed).
Interval ratio_interval(const std::vector<double>& before, const std::vector<double>& after);
/// @brief The verdict for an interval of after / before.
/// @param threshold Relative change that matters, e.g. 0.03.
/// @param difference_s |median after - median before| of a sample [s].
/// @param floor_s Noise floor of a sample [s].
Verdict judge(Interval ratio, double threshold, double difference_s, double floor_s);

/// @brief How the time of a sample changed.
struct Change
{
    double before_s = 0; ///< median of a sample [s]
    double after_s = 0;  ///< median of a sample [s]
    Interval ratio;      ///< of after / before
};

/// @brief One compared pair.
struct Comparison
{
    std::string id;      ///< case id
    std::string variant; ///< its variant
    std::string timed;   ///< what was timed
    Verdict verdict = Verdict::ineligible;
    std::string reason;           ///< why it is ineligible
    std::optional<Change> change; ///< unless it is ineligible
};

/// @brief Compare result documents (the text --json wrote). Several documents
///        of one side pool their samples.
/// @throws std::invalid_argument when a text is no result document or nothing pairs.
std::vector<Comparison> compare(const std::vector<std::string>& before, const std::vector<std::string>& after);

/// @brief The comparison as a table for a terminal or a pull request.
std::string table(const std::vector<Comparison>& rows);

} // namespace atv_perf
