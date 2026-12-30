#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/observe/esp_charges.h"
#include "atomiverse/cpu/observe/resp_charges.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <numeric>
#include <string>

namespace
{
using namespace ATV;
using namespace atv_perf;

// Round coordinates (bohr) and potentials (Hartree/e) as in the E16.7 sample records.
double sample(double value)
{
    char buffer[32];
    const auto end = std::to_chars(std::begin(buffer), std::end(buffer), value, std::chars_format::scientific, 7);
    if (end.ec != std::errc{} || std::from_chars(buffer, end.ptr, value).ec != std::errc{})
        throw std::runtime_error("Cannot round ESP sample");
    return value;
}

// atv_perf run --case observe.resp-two-stage-cpu --size 220 --threads 1 --warmup 1 --repeats 1
// C220H442O, 663 atoms, 23841 MK probes, 663 then 440 free groups. Warm, alternating runs
// on AMD EPYC 9655 with one busy thread each (one-minute load 103–275). Best of five for
// native (0.145088 s) and AmberTools 26.0 resp (62.344796 s), three for Python fit_two_stage (0.159743 s).
// Two resp -O invocations (iqopt 1 then 2, qwt .0005 then .001, ihfree 1) include file I/O
// and the -t to -q handoff. All three exclude grid and sample generation.
ATV_PERF_CASE(s, {"observe.resp-two-stage-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Two-stage RESP on a primary alcohol with explicit hydrogen",
                  {"default"}})
{
    using Fit = cpu::RESPCharges;
    const int length = s.size(220);
    if (length < 2 || length > 33332)
        throw UsageError("Supply at least two carbons and at most 99999 atoms");
    const int n = 3 * length + 3;
    cpu::Frame frame(n);
    auto& block = frame.blocks.try_emplace("resp", n).first->second;
    for (auto key : {Fit::group_1, Fit::frozen_1, Fit::group_2, Fit::frozen_2})
        block.insert(key.key, {.dtype = key.dtype});
    std::vector<std::array<double, 3>> sites;
    std::vector<double> charges;
    auto add = [&](int species, double x, double y, double z, double q, int label = 0) {
        const int index = static_cast<int>(sites.size());
        sites.push_back({x, y, z});
        auto& site = sites.back();
        for (double& a : site)
            a = sample(a * units::kAngstromInBohr);
        frame.span(kAtom_atomic_number)[index] = species;
        frame.span(kAtom_x)[index] = site[0] / units::kAngstromInBohr;
        frame.span(kAtom_y)[index] = site[1] / units::kAngstromInBohr;
        frame.span(kAtom_z)[index] = site[2] / units::kAngstromInBohr;
        frame.span(Fit::group_2)[index] = label;
        charges.push_back(q);
    };
    for (int i = 0; i < length; ++i)
    {
        const double x = 1.26 * i;
        const double sign = i % 2 ? 1. : -1.;
        const double y = .44 * sign;
        add(6, x, y, 0., i == 0 ? -.18 : (i == length - 1 ? .18 : -.12));
        add(1, x, y + .63 * sign, .89, .06, i + 1);
        add(1, x, y + .63 * sign, -.89, .06, i + 1);
        if (i == 0)
            add(1, -.91, .16, 0., .06, i + 1);
        if (i == length - 1)
        {
            add(8, x + 1.16, y - .82 * sign, 0., -.7);
            add(1, x + 1.95, y - .27 * sign, 0., .4);
        }
    }
    frame.span(Fit::frozen_2)[n - 2] = frame.span(Fit::frozen_2)[n - 1] = 1;
    auto grid = cpu::MKCharges{}.grid(frame);
    std::vector<double> values;
    for (auto& p : grid)
    {
        for (double& a : p)
            a = sample(a * units::kAngstromInBohr);
        double v = 0.;
        for (int i = 0; i < n; ++i)
        {
            const double dx = p[0] - sites[i][0];
            const double dy = p[1] - sites[i][1];
            const double dz = p[2] - sites[i][2];
            v += charges[i] / std::sqrt(dx * dx + dy * dy + dz * dz);
        }
        values.push_back(sample(v));
        for (double& a : p)
            a /= units::kAngstromInBohr;
    }
    std::pair<std::vector<double>, std::vector<double>> q;
    auto run = [&] { q = Fit{}.fit_two_stage(values, grid, frame, 0.); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("atoms", n, "count");
    s.metric("probes", grid.size(), "count");
    double residual = 0.;
    for (const auto* stage : {&q.first, &q.second})
        residual = std::max(residual, std::abs(std::accumulate(stage->begin(), stage->end(), 0.)));
    for (int i = 1; i < n - 2; ++i)
    {
        if (frame.span(Fit::group_2)[i] != 0 && frame.span(Fit::group_2)[i] == frame.span(Fit::group_2)[i - 1])
            residual = std::max(residual, std::abs(q.second[i] - q.second[i - 1]));
    }
    for (int i = n - 2; i < n; ++i)
    {
        const double frozen = std::stod(std::format("{:.6f}", q.first[i]));
        residual = std::max(residual, std::abs(q.second[i] - frozen));
    }
    s.check_invariant("constraints", residual, 1e-10, "e", "Neutral molecule, tied alkyl H and fixed hydroxyl");
    s.metric("oxygen", q.second[n - 2], "e");
}
} // namespace
