/// @file benchmarks/perf/core/compare.cpp
/// @brief Pairing, eligibility and statistics of two sets of results.
#include "compare.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <random>
#include <ranges>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace atv_perf
{
namespace
{
using nlohmann::json;

constexpr std::size_t kMinSamples = 5;
constexpr double kClockTolerance = 0.05;
/// NVML clock event bits that slow the GPU down: power cap, hardware slowdown,
/// sync boost, thermal slowdowns, power brake. Idle and user clock settings
/// are not among them.
constexpr unsigned long long kThrottle = 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80;

struct Side
{
    json result; ///< the first document's result of this key
    std::vector<double> seconds;
    std::vector<double> clocks; ///< SM clock [MHz] while a sample ran
    unsigned long long reasons = 0;
    std::vector<std::string> problems;
};

std::string key_of(const json& result)
{
    json key = result.at("case");
    for (const char* volatile_field : {"summary", "threshold", "floor_seconds", "scope"})
        key.erase(volatile_field);
    key.at("params").erase("repeats");
    return key.dump();
}

void add(Side& side, const json& r)
{
    if (side.result.is_null())
        side.result = r;
    if (r.at("status") != "ok")
        side.problems.push_back(r.at("status").get<std::string>() + ": " + r.value("reason", json("")).dump());
    if (r.at("checks").empty())
        side.problems.emplace_back("no correctness check");
    if (r.at("timing") != "off" || r.at("profiled").get<bool>())
        side.problems.emplace_back("instrumented run");
    for (const auto& s : r.at("samples"))
    {
        side.seconds.push_back(s.at("seconds"));
        for (const auto& g : r.at("gpu_clocks"))
        {
            const double at = g.at("unix_s");
            const unsigned long long reasons = g.at("event_reasons");
            const bool idle = (reasons & 1U) != 0;
            if (at < s.at("start_unix_s").get<double>() || at > s.at("end_unix_s").get<double>() || idle)
                continue;
            side.clocks.push_back(g.at("sm_mhz"));
            side.reasons |= reasons;
        }
    }
}

std::map<std::string, Side> read(const std::vector<std::string>& documents)
{
    std::map<std::string, Side> sides;
    for (const auto& text : documents)
    {
        const json doc = json::parse(text, nullptr, false);
        if (!doc.is_array())
            throw std::invalid_argument("not a result document of atv_perf run --json");
        for (const auto& r : doc)
        {
            if (r.value("schema", "") != "atomiverse.perf-result/2")
                throw std::invalid_argument("not an atomiverse.perf-result/2 object");
            add(sides[key_of(r)], r);
        }
    }
    return sides;
}

void check_side(const Side& side, const std::string& name, std::vector<std::string>& why)
{
    for (const auto& p : side.problems)
        why.push_back(std::format("{}: {}", name, p));
    if (side.seconds.size() < kMinSamples)
        why.push_back(std::format("{}: {} samples, needs {}", name, side.seconds.size(), kMinSamples));
    if (side.result.at("case").at("backend") != "cuda")
        return;
    if (side.clocks.empty())
    {
        why.push_back(name + ": no GPU clock reading inside a sample (raise --steps or --repeats)");
        return;
    }
    const auto [low, high] = std::ranges::minmax(side.clocks);
    if (high > (1 + kClockTolerance) * low)
        why.push_back(std::format("{}: SM clock moved {:.0f}-{:.0f} MHz (raise --warmup)", name, low, high));
    if ((side.reasons & kThrottle) != 0)
        why.push_back(std::format("{}: the GPU throttled (event bits {:#x})", name, side.reasons & kThrottle));
}

/// Why the two sides may not be compared; empty when they may.
std::vector<std::string> problems(const Side& a, const Side& b)
{
    std::vector<std::string> why;
    check_side(a, "before", why);
    check_side(b, "after", why);
    const auto same = [&](const char* object, const char* field) {
        const json& x = a.result.at(object);
        const json& y = b.result.at(object);
        if (x.is_object() && y.is_object() && x.at(field) != y.at(field))
            why.push_back(std::format("{} differs: {} and {}", field, x.at(field).dump(), y.at(field).dump()));
    };
    if (a.result.at("timed") != b.result.at("timed"))
        why.emplace_back("the two sides timed different things");
    for (const char* field : {"cuda_prec_mode", "real_storage", "real_work", "build_type"})
        same("build", field);
    for (const char* field : {"name", "cc", "cuda_driver"})
        same("device", field);
    same("host", "cpu_model");
    if (!a.clocks.empty() && !b.clocks.empty())
    {
        const double x = median(a.clocks);
        const double y = median(b.clocks);
        if (std::max(x, y) > (1 + kClockTolerance) * std::min(x, y))
            why.push_back(std::format("SM clock differs: {:.0f} and {:.0f} MHz", x, y));
    }
    return why;
}

double resampled_median(const std::vector<double>& values, std::mt19937_64& rng)
{
    std::vector<double> draw(values.size());
    for (double& d : draw)
        d = values[rng() % values.size()];
    return median(std::move(draw));
}
} // namespace

const char* to_string(Verdict v)
{
    switch (v)
    {
    case Verdict::regressed:
        return "regressed";
    case Verdict::improved:
        return "improved";
    case Verdict::unchanged:
        return "unchanged";
    case Verdict::inconclusive:
        return "inconclusive";
    case Verdict::ineligible:
        return "ineligible";
    }
    return "?";
}

double median(std::vector<double> values)
{
    if (values.empty())
        throw std::invalid_argument("the median of no values");
    std::ranges::sort(values);
    const std::size_t half = values.size() / 2;
    return values.size() % 2 != 0 ? values[half] : 0.5 * (values[half - 1] + values[half]);
}

Interval ratio_interval(const std::vector<double>& before, const std::vector<double>& after)
{
    constexpr int kDraws = 2000;
    std::mt19937_64 rng(20261229); // NOLINT(bugprone-random-generator-seed): the same samples give the same verdict
    std::vector<double> ratios(kDraws);
    for (double& r : ratios)
    {
        const double b = resampled_median(before, rng);
        r = resampled_median(after, rng) / b;
    }
    std::ranges::sort(ratios);
    return {ratios[kDraws * 25 / 1000], ratios[(kDraws * 975 / 1000) - 1]};
}

Verdict judge(Interval ratio, double threshold, double difference_s, double floor_s)
{
    const bool material = difference_s > floor_s;
    if (ratio.low > 1 + threshold && material)
        return Verdict::regressed;
    if (ratio.high < 1 - threshold && material)
        return Verdict::improved;
    if (ratio.low >= 1 - threshold && ratio.high <= 1 + threshold)
        return Verdict::unchanged;
    return Verdict::inconclusive;
}

std::vector<Comparison> compare(const std::vector<std::string>& before, const std::vector<std::string>& after)
{
    const auto left = read(before);
    const auto right = read(after);
    std::vector<Comparison> rows;
    for (const auto& [key, a] : left)
    {
        const auto found = right.find(key);
        if (found == right.end())
            continue;
        const Side& b = found->second;
        const json& info = a.result.at("case");
        const json& timed = a.result.at("timed");
        Comparison row;
        row.id = info.at("id");
        row.variant = info.at("variant");
        row.timed = timed.at("type").get<std::string>() + " " + timed.at("name").get<std::string>();
        for (const auto& why : problems(a, b))
            row.reason += (row.reason.empty() ? "" : "; ") + why;
        if (row.reason.empty())
        {
            const Change change{median(a.seconds), median(b.seconds), ratio_interval(a.seconds, b.seconds)};
            row.change = change;
            row.verdict = judge(change.ratio, info.at("threshold"), std::abs(change.after_s - change.before_s),
                                info.at("floor_seconds"));
        }
        rows.push_back(std::move(row));
    }
    if (rows.empty())
        throw std::invalid_argument("no result before pairs with one after (case, variant, parameters)");
    return rows;
}

std::string table(const std::vector<Comparison>& rows)
{
    std::string out = "| case | variant | timed | before | after | after / before [95 %] | verdict |\n"
                      "| --- | --- | --- | --- | --- | --- | --- |\n";
    for (const auto& r : rows)
    {
        out += std::format("| {} | {} | {} | ", r.id, r.variant, r.timed);
        if (const auto& c = r.change)
        {
            out += std::format("{:.4f} ms | {:.4f} ms | {:.4f} [{:.4f}, {:.4f}] | {} |\n", c->before_s * 1e3,
                               c->after_s * 1e3, c->after_s / c->before_s, c->ratio.low, c->ratio.high,
                               to_string(r.verdict));
        }
        else
        {
            out += std::format("- | - | - | {} ({}) |\n", to_string(r.verdict), r.reason);
        }
    }
    return out;
}

} // namespace atv_perf
