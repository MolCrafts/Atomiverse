#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/potentials/dispersion_d3.h"
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using cpu::DispersionD3;

TEST(DispersionD3, ConstructorRejectsInvalidCutoffsAndFits)
{
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(DispersionD3("atm"), std::invalid_argument);
    EXPECT_THROW(DispersionD3("bj", "unknown"), std::invalid_argument);
    EXPECT_THROW(DispersionD3("bj", "pbe", 9, 0), std::invalid_argument);
    EXPECT_THROW(DispersionD3("bj", "pbe", 4, 5), std::invalid_argument);
    EXPECT_THROW(DispersionD3("bj", "pbe", nan, 4), std::invalid_argument);
    EXPECT_THROW(DispersionD3("bj", "pbe", 9, nan), std::invalid_argument);
    EXPECT_THROW(DispersionD3("bj", "pbe", std::numeric_limits<double>::infinity(), 4), std::invalid_argument);
}

TEST(DispersionD3, LaunchSeparatesForceAndStressRequests)
{
    // LAMMPS 22 Jul 2025 Update 4, units metal, dispersion/d3 bj pbe 9 4.5,
    // periodic C (1,2,3) and O (2.4,2,3), run 0. pe, fx[1], pair pxx * V / 1.6021765e6.
    constexpr double energy = -0.011159326254070413;
    constexpr double fx = 8.733139238811963e-05;
    constexpr double xx = -0.00012226394934336749;
    DispersionD3 term("bj", "pbe", 9, 4.5);
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            cpu::Frame frame(2);
            frame.box = cpu::Box::cubic(22);
            for (int i = 0; i < 2; ++i)
            {
                frame.span(kAtom_tag)[i] = i + 1;
                frame.span(kAtom_atomic_number)[i] = i == 0 ? 6 : 8;
                frame.span(kAtom_x)[i] = i == 0 ? 1 : 2.4;
                frame.span(kAtom_y)[i] = 2;
                frame.span(kAtom_z)[i] = 3;
            }
            test::ListedFrame data(frame, term.neighbor_cutoff());
            auto& ctx = data.context;
            ctx.units = units::from_style("metal");
            term.build({ctx, frame});
            term.launch({ctx, frame, 0, 0, force, stress});
            ctx.md.chunk_forces->flush();
            EXPECT_NEAR(frame.meta.get(kEnergyPair), energy, -energy * 1e-8);
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), frame.meta.get(kEnergyPair));
            EXPECT_NEAR(frame.span(kAtom_fx)[0], force ? fx : 0., force ? fx * 1e-8 : 0.);
            EXPECT_NEAR(frame.meta.get(kStress)[0], stress ? xx : 0., stress ? -xx * 1e-8 : 0.);
        }
    }
}
} // namespace
