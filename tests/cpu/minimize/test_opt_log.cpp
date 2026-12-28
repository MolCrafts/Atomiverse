/// @file tests/cpu/minimize/test_opt_log.cpp
/// @brief Unit tests of `cpu::minimizer::OptLog` (cpu/minimize/opt_log.h):
///        the LAMMPS `minimize` thermo step convention of its rows, bound in
///        a minimization.
///
/// Fixture, oracles and the convention itself: `minimize_output_helpers.h`.

#include <cmath>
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

using namespace ATV;

namespace mo = atv_test::minimize_output;

// Row 0 is the initial state; row s the state after s iterations; the
// early stop after 5 ends on row 5 without repeating it.
TEST(OptLog, LaunchWritesTheStateAfterEachIterationOnce)
{
    const std::string path = mo::fresh_tmp("atv_min_optlog.tsv");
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
