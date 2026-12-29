#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/path/internal/rpmd_contraction.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

using namespace ATV;
using cpu::path::internal::RpmdContraction;

TEST(RpmdContraction, ValidateRejectsInvalidCounts)
{
    for (int m : {-1, 0, 2, 4, 6, 9})
        EXPECT_THROW(RpmdContraction::validate(8, m), std::invalid_argument);
}

TEST(RpmdContraction, ProjectRetainsCompleteFourierPairsAndFullNyquist)
{
    for (int p : {7, 8})
    {
        cpu::ReplicaSet ring(cpu::Frame(1), cpu::IdentityReplication(std::vector<double>(p)));
        for (int m : {1, 3, 5, p})
        {
            RpmdContraction map(ring, m);
            for (int k = 0; k <= p / 2; ++k)
            {
                for (int b = 0; b < p; ++b)
                {
                    const double phase = 2 * std::numbers::pi * k * b / p;
                    ring.frame(b).span(kAtom_x)[0] = std::cos(phase);
                    ring.frame(b).span(kAtom_y)[0] = std::sin(phase);
                }
                map.project();
                for (int a = 0; a < m; ++a)
                {
                    const double phase = 2 * std::numbers::pi * k * a / m;
                    EXPECT_NEAR(map.copy(a).span(kAtom_x)[0], k <= m / 2 ? std::cos(phase) : 0., 1e-12);
                    EXPECT_NEAR(map.copy(a).span(kAtom_y)[0], k <= m / 2 ? std::sin(phase) : 0., 1e-12);
                }
            }
        }
    }
}

TEST(RpmdContraction, ExpandAppliesScaledAdjointAndCombinesForcesOnce)
{
    cpu::ReplicaSet ring(cpu::Frame(513), cpu::IdentityReplication(std::vector<double>(8)));
    for (int m : {1, 3, 5, 8})
    {
        RpmdContraction map(ring, m);
        for (int b = 0; b < 8; ++b)
        {
            ring.frame(b).span(kAtom_z)[512] = b * b;
            ring.frame(b).span(kAtom_fz)[512] = 2.;
        }
        map.project();
        double work = 0;
        for (int a = 0; a < m; ++a)
        {
            map.copy(a).span(kAtom_fz)[512] = a + 1;
            work += map.copy(a).span(kAtom_z)[512] * (a + 1);
        }
        double combined[8];
        for (bool add : {true, false})
        {
            map.expand(add);
            double expanded = 0;
            for (int b = 0; b < 8; ++b)
            {
                const double force = ring.frame(b).span(kAtom_fz)[512];
                const double slow = force - (add ? 2. : 0.);
                if (add)
                {
                    combined[b] = force;
                }
                else
                {
                    EXPECT_NEAR(combined[b], slow + 2., 1e-12);
                }
                expanded += slow * b * b;
            }
            EXPECT_NEAR(expanded, 8. * work / m, 1e-12);
        }
    }
}
