/// @file tests/cpu/minimize/test_opt_log.cpp
/// @brief Unit tests of `cpu::minimizer::OptLog` (cpu/minimize/opt_log.h):
///        the LAMMPS `minimize` thermo step convention of its rows, bound in
///        a minimization.
///
/// Fixture, oracles and the convention itself: `minimize_output_helpers.h`.

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/opt_log.h"

#include "cpu/minimize/minimize_output_helpers.h"
#include "support/log_capture.h"

using namespace ATV;

namespace mo = atv_test::minimize_output;

// Row 0 is the initial state; row s the state after s iterations; the
// early stop after 5 ends on row 5 without repeating it.
TEST(OptLog, LaunchWritesTheStateAfterEachIterationOnce)
{
    const std::string path = atv_test::fresh_tmp_store("atv_min_optlog.tsv");
    {
        cpu::Frame frame = mo::make_frame();
        cpu::minimizer::Minimize opt;
        mo::mount(opt);
        opt.add_criterion(mo::StopAfter{5});
        opt.on(minimizer::Phase::end_of_step).add(cpu::minimizer::OptLog{path});
        opt.build();
        opt.run(frame, 50);
    }
    std::ifstream in(path);
    std::string line;
    std::getline(in, line); // header
    std::vector<long long> steps;
    while (std::getline(in, line))
    {
        std::istringstream ss(line);
        long long step = 0;
        double e = 0;
        double fmax = 0;
        double frms = 0;
        double dx = 0;
        ASSERT_TRUE(static_cast<bool>(ss >> step >> e >> fmax >> frms >> dx)) << line;
        steps.push_back(step);
        const double want = mo::energy_after(static_cast<int>(step));
        EXPECT_NEAR(e, want, 1e-5 * std::abs(want)) << "step " << step;
        if (step == 0)
        {
            EXPECT_EQ(dx, 0.0);
        }
    }
    EXPECT_EQ(steps, (std::vector<long long>{0, 1, 2, 3, 4, 5}));
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// The columns of the C format strings "%6s  %15s  %12s" and "%6lld  %15.8e
// %12.6e", on the logger of the other tables.
TEST(OptLog, LaunchPrintsTheTableOnTheReportLogger)
{
    const std::string path = atv_test::fresh_tmp_store("atv_min_optlog_print.tsv");
    atv_test::LogCapture log{&report_logger};
    {
        cpu::Frame frame = mo::make_frame();
        cpu::minimizer::Minimize opt;
        mo::mount(opt);
        opt.on(minimizer::Phase::end_of_step).add(cpu::minimizer::OptLog{path, true});
        opt.build();
        opt.run(frame, 1);
    }
    std::istringstream text(log.text());
    std::string line;
    std::getline(text, line);
    EXPECT_EQ(line, "  step            E[eV]         max_F         rms_F          |dx|");
    std::array<char, 128> want{};
    double values[4];
    for (long long step = 0; step < 2; ++step)
    {
        ASSERT_TRUE(std::getline(text, line));
        std::istringstream row(line);
        long long got = -1;
        ASSERT_TRUE(static_cast<bool>(row >> got >> values[0] >> values[1] >> values[2] >> values[3])) << line;
        std::snprintf(want.data(), want.size(), "%6lld  %15.8e  %12.6e  %12.6e  %12.6e", step, values[0], values[1],
                      values[2], values[3]);
        EXPECT_EQ(line, want.data());
    }
    EXPECT_FALSE(std::getline(text, line));
    std::error_code ec;
    std::filesystem::remove(path, ec);
}
