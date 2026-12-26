#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/path/internal/pimd_modes.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numeric>

using namespace ATV;
using cpu::path::internal::PimdModes;

TEST(PimdModes, ConstructorOrthonormalOddAndEvenBases) {
    cpu::Frame f(1);
    for (int p : {2, 3, 4, 5, 8}) {
        PimdModes modes(f, p, 1, 1, 1, 0, 1);
        for (int j = 0; j < p; ++j)
            for (int k = 0; k < p; ++k) {
                double dot = 0;
                for (int s = 0; s < p; ++s)
                    dot += modes.basis[s * p + j] * modes.basis[s * p + k];
                EXPECT_NEAR(dot, j == k ? 1. : 0., 1e-14);
            }
    }
}

TEST(PimdModes, ConstructorRejectsNonfiniteInput) {
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = NAN;
    EXPECT_THROW(PimdModes(f, 3, 1, 1, 1, 0, 1), std::invalid_argument);
}

TEST(PimdModes, AdvanceMatchesFourierImpulseAndFreeDrift) {
    // Independent x and vx pins from regressions/path/pimd/analytic.jsonl.
    struct Impulse {
        double mass, thermal, spring, trap, time;
        std::vector<double> x, vx;
    };
    const Impulse cases[] = {
        {1,
         0.75,
         44.41321980490211,
         0,
         0.042,
         {1.4229998407032727, 1.0980001592967272},
         {-1.313842391109721, 1.813842391109721}},
        {2,
         1.5,
         532.9586376588254,
         3,
         0.018000000000000002,
         {1.4829831599636238, 1.1398022667339875, 1.1398022667339878},
         {-3.66788414245109, 2.1582300504414045, 2.1582300504414036}},
        {0.000414570786250487,
         0.025851999786435535,
         2.5580877570403535,
         0.7,
         0.0024000000000000002,
         {1.5283806318984365, 1.152229098246969, 1.1452626793066698,
          1.152229098246969},
         {-17.87104285153262, 1.4423138180851474, -4.247535787673014,
          1.4423138180851458}},
        {0.0002072853931252435,
         0.012925999893217768,
         0.39970121203755526,
         0,
         0.0042,
         {1.5564000059681204, 1.1780618369701046, 1.1713631600458352,
          1.1713631600458352, 1.1780618369701046},
         {-6.387599959699534, 3.4806074548434105, 0.33819252500635555,
          0.33819252500635566, 3.4806074548434105}},
    };
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = 1.25;
    f.span(kAtom_vx)[0] = 0.25;
    for (const auto& pin : cases) {
        const int p = static_cast<int>(pin.x.size());
        std::vector<double> ids(p);
        std::iota(ids.begin(), ids.end(), 0.);
        cpu::IdentityReplication replication(std::move(ids));
        cpu::ReplicaSet band(f, replication);
        ASSERT_EQ(band.size(), p);
        PimdModes modes(f, p, pin.mass, pin.thermal, pin.spring, pin.trap, 1);
        // A unit impulse at bead zero projects onto the cosine columns.
        for (int j = 1; j < p; ++j) {
            const double projection =
                j > p / 2 ? 0 : std::sqrt((2 * j == p ? 1. : 2.) / p);
            modes.q[3 * j] = 0.4 * projection;
            modes.v[3 * j] = -0.35 * projection;
        }
        modes.advance(pin.time, band);
        for (int s = 0; s < p; ++s) {
            EXPECT_NEAR(band.frame(s).span(kAtom_x)[0], pin.x[s], 1e-12);
            EXPECT_NEAR(band.frame(s).span(kAtom_vx)[0], pin.vx[s], 1e-12);
        }
    }
}

TEST(PimdModes, AdvanceConservesTrappedEnergyAndReverses) {
    cpu::Frame f(1);
    cpu::IdentityReplication replication({0, 1, 2, 3});
    cpu::ReplicaSet band(f, replication);
    PimdModes modes(f, 4, 2, 1, 3, 4, 1);
    const auto q = modes.q, v = modes.v;
    modes.advance(.37, band);
    for (int i = 0; i < 12; ++i) {
        const double a[] = {4, 10, 16, 10};
        EXPECT_NEAR(a[i / 3] * q[i] * q[i] + 2 * v[i] * v[i],
                    a[i / 3] * modes.q[i] * modes.q[i]
                        + 2 * modes.v[i] * modes.v[i],
                    1e-12);
    }
    modes.advance(-.37, band);
    for (int i = 0; i < 12; ++i) {
        EXPECT_NEAR(modes.q[i], q[i], 1e-13);
        EXPECT_NEAR(modes.v[i], v[i], 1e-13);
    }
}
