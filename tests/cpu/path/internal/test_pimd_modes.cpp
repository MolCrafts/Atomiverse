#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/path/internal/pimd_modes.h"
#include "pimd_helpers.h"
#include <cmath>
#include <gtest/gtest.h>

using namespace ATV;
using cpu::path::internal::PimdModes;

TEST(PimdModes, BasisOrthonormalOddAndEvenBases)
{
    cpu::Frame f(1);
    for (int p : {2, 3, 4, 5, 8})
    {
        PimdModes modes(f, p, 1, 1, 1, 0, 1);
        for (int j = 0; j < p; ++j)
        {
            for (int k = 0; k < p; ++k)
            {
                double dot = 0;
                for (int s = 0; s < p; ++s)
                    dot += modes.basis(s, j) * modes.basis(s, k);
                EXPECT_NEAR(dot, j == k ? 1. : 0., 1e-14);
            }
        }
    }
}

TEST(PimdModes, ConstructorRejectsNonfiniteInput)
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = NAN;
    EXPECT_THROW(PimdModes(f, 3, 1, 1, 1, 0, 1), std::invalid_argument);
}

TEST(PimdModes, AdvanceMatchesFourierImpulseAndFreeDrift)
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = 1.25;
    f.span(kAtom_vx)[0] = 0.25;
    for (const auto& pin : atv_test::pimd_impulses)
    {
        const int p = static_cast<int>(pin.x.size());
        PimdModes modes(f, p, pin.mass, pin.thermal, pin.spring, pin.trap, 1);
        // A unit impulse at bead zero projects onto the cosine columns.
        for (std::size_t j = 1; j < pin.x.size(); ++j)
        {
            const double projection = j > pin.x.size() / 2 ? 0 : std::sqrt((2 * j == pin.x.size() ? 1. : 2.) / p);
            modes.positions()[3 * j] = 0.4 * projection;
            modes.velocities()[3 * j] = -0.35 * projection;
        }
        modes.advance(pin.time);
        for (int s = 0; s < p; ++s)
        {
            double x = 0;
            double vx = 0;
            for (std::size_t j = 0; j < pin.x.size(); ++j)
            {
                const double b = modes.basis(s, static_cast<int>(j));
                x += b * modes.positions()[3 * j];
                vx += b * modes.velocities()[3 * j];
            }
            EXPECT_NEAR(x, pin.x[s], 1e-12);
            EXPECT_NEAR(vx, pin.vx[s], 1e-12);
        }
    }
}

TEST(PimdModes, AdvanceConservesTrappedEnergyAndReverses)
{
    cpu::Frame f(1);
    PimdModes modes(f, 4, 2, 1, 3, 4, 1);
    const std::vector<double> q(modes.positions().begin(), modes.positions().end());
    const std::vector<double> v(modes.velocities().begin(), modes.velocities().end());
    modes.advance(.37);
    for (int i = 0; i < 12; ++i)
    {
        const double a[] = {4, 10, 16, 10};
        EXPECT_NEAR(a[i / 3] * q[i] * q[i] + 2 * v[i] * v[i],
                    a[i / 3] * modes.positions()[i] * modes.positions()[i] +
                        2 * modes.velocities()[i] * modes.velocities()[i],
                    1e-12);
    }
    modes.advance(-.37);
    for (int i = 0; i < 12; ++i)
    {
        EXPECT_NEAR(modes.positions()[i], q[i], 1e-13);
        EXPECT_NEAR(modes.velocities()[i], v[i], 1e-13);
    }
}
