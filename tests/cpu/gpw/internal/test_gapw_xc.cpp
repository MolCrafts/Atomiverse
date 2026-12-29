/// @file One-center restricted PBE energy and primitive matrix pins.
#include "atomiverse/cpu/gpw/internal/gapw_xc.h"
#include "support/reference.h"

#include <array>
#include <gtest/gtest.h>

namespace
{
using ATV::cpu::gpw::internal::GapwProducts;
using ATV::cpu::gpw::internal::GapwXc;

TEST(GapwXc, EvaluateFrozenWater)
{
    // CP2K 2026.2 (9e9476c), periodic 10 Å cube. O (5.05,5.02,5.11),
    // H (5.03,5.80,4.53), H (4.94,4.28,4.49) Å. GAPW PBE DZVP-ALL/ALL,
    // FORCE_PAW, GC_SIMPLE 80/160/320 x Lebedev 302, GAPW_ACCURATE_XCINT F,
    // LMAXN0 2, four grids 600/60 Ry. EPS_DEFAULT/EPSFIT/EPSISO/EPSRHO0
    // 1e-12/1e-6/1e-12/1e-10, density and gradient cutoffs 1e-10.
    // Atomic guess, diagonalization, Broyden alpha 0.3, EPS_SCF 1e-10.
    // Final calculate_vxc_atom: exc1, exc_h/s and cpc_h/s : delta(prj_gather
    // of ga_Vlocal_gb_h/s). Reorder both axes from -l..l to 0,+1,-1,...
    // before packing Dh, Ds, Vh, Vs. At 320 points EPS_SCF 1e-11 changed
    // the total energy by 1.19e-10 Ha and exc1 by 8.11e-12 Ha.
    atv_test::Reference in("gapw_xc");
    int kinds = 0;
    int atoms = 0;
    in(kinds, atoms);
    ASSERT_EQ(kinds, 2);
    ASSERT_EQ(atoms, 3);
    std::array<std::vector<std::pair<int, double>>, 2> shells;
    std::array<int, 2> sizes{};
    for (int k = 0; k < kinds; ++k)
    {
        int z = 0;
        double core = 0;
        int count = 0;
        in(z, core, count);
        for (int i = 0; i < count; ++i)
        {
            auto& [l, a] = shells[k].emplace_back();
            in(l, a);
            sizes[k] += 2 * l + 1;
        }
    }
    std::vector<double> scratch;
    for (const int points : {80, 160, 320})
    {
        int grid = 0;
        double exc = 0;
        in(grid, exc);
        ASSERT_EQ(grid, points);
        SCOPED_TRACE(points);
        double total = 0;
        for (int atom = 0; atom < atoms; ++atom)
        {
            SCOPED_TRACE(atom);
            int kind = 0;
            std::array<double, 2> energy{};
            std::array<double, 2> trace{};
            in(kind, energy, trace);
            ASSERT_EQ(kind, atom == 0 ? 1 : 2);
            const int n = sizes[kind - 1];
            const int pairs = n * (n + 1) / 2;
            std::array<std::vector<double>, 4> data;
            for (auto& triangle : data)
            {
                triangle.resize(pairs);
                for (auto& v : triangle)
                    in(v);
            }
            const GapwXc xc(GapwProducts{shells[kind - 1]}, grid);
            double delta = 0;
            double contraction = 0;
            for (int side = 0; side < 2; ++side)
            {
                SCOPED_TRACE(side);
                std::vector<double> v(pairs);
                const double e = xc.evaluate(data[side], v, scratch);
                EXPECT_NEAR(e, energy[side], 1e-5);
                double t = 0;
                int p = 0;
                for (int i = 0; i < n; ++i)
                {
                    for (int j = 0; j <= i; ++j, ++p)
                    {
                        EXPECT_NEAR(v[p], data[side + 2][p], 1e-5) << i << ", " << j;
                        t += (i == j ? 1 : 2) * v[p] * data[side][p];
                    }
                }
                EXPECT_NEAR(t, trace[side], 1e-5);
                delta += side == 0 ? e : -e;
                contraction += side == 0 ? t : -t;
            }
            EXPECT_NEAR(delta, energy[0] - energy[1], 1e-5);
            EXPECT_NEAR(contraction, trace[0] - trace[1], 1e-5);
            total += delta;
        }
        EXPECT_NEAR(total, exc, 1e-5);
    }
}

TEST(GapwXc, EvaluateVacuum)
{
    // Below the density cutoff both the functional and its variation vanish.
    const std::array shells{std::pair{0, 1.}, std::pair{1, 0.5}};
    const GapwXc xc(GapwProducts{shells}, 17);
    std::array<double, 10> density{};
    std::array<double, 10> potential{};
    potential.fill(1);
    std::vector<double> scratch;
    EXPECT_EQ(xc.evaluate(density, potential, scratch), 0.);
    EXPECT_EQ(potential, density);
}
} // namespace
