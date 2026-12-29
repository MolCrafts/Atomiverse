/// @file tests/cpu/scf/test_ccsd.cpp
/// @brief Unit tests of `cpu::scf::spin_orbital_solution`
///        (cpu/scf/internal/ccsd_pack.h).

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/scf/internal/ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

using namespace ATV::cpu::scf;

namespace
{

/// Two occupied and three virtual orbitals, separable integrals
/// (pq|rs) = M_pq M_rs, after two amplitude steps.
struct Amplitudes
{
    internal::IntegralWorkspace ints;
    xt::xtensor<double, 1> eps = {-2.0, -1.0, 1.0, 2.0, 3.0};

    CcsdSpatialCycle solve()
    {
        const RealMatrix m = {{0.2, 0.1, 0.3, 0.0, 0.4},
                              {0.1, 0.3, 0.0, 0.2, 0.1},
                              {0.3, 0.0, 0.1, 0.2, 0.0},
                              {0.0, 0.2, 0.2, 0.4, 0.3},
                              {0.4, 0.1, 0.0, 0.3, 0.5}};
        ints.ERI.resize({5, 5, 5, 5});
        for (int p = 0; p < 5; ++p)
        {
            for (int q = 0; q < 5; ++q)
            {
                for (int r = 0; r < 5; ++r)
                {
                    for (int s = 0; s < 5; ++s)
                        ints.ERI(p, q, r, s) = m(p, q) * m(r, s);
                }
            }
        }
        const SlaterDeterminant det(xt::eye<double>(5), eps, {1, 1, 0, 0, 0}, 2);
        CcsdSpatialCycle cycle(ints.view(), det, -3.0, 0);
        for (int step = 0; step < 2; ++step)
        {
            cycle.update();
            cycle.mix();
        }
        cycle.energy();
        return cycle;
    }
};

} // namespace

TEST(SpinOrbitalSolution, KeepsCorrelationEnergyOfSpatialAmplitudes)
{
    Amplitudes amplitudes;
    const CcsdSpatialCycle cycle = amplitudes.solve();
    const CCSDSolution sol = spin_orbital_solution(cycle, amplitudes.eps, {cycle.e_corr, -3.0 + cycle.e_corr, 2, true});
    ASSERT_EQ(sol.no, 4);
    ASSERT_EQ(sol.nv, 6);
    // E = 1/4 sum <ij||ab> t_ij^ab + 1/2 sum <ij||ab> t_i^a t_j^b.
    double energy = 0.0;
    for (int i = 0; i < sol.no; ++i)
    {
        for (int j = 0; j < sol.no; ++j)
        {
            for (int a = 0; a < sol.nv; ++a)
            {
                for (int b = 0; b < sol.nv; ++b)
                    energy += sol.oovv(i, j, a, b) * (0.25 * sol.t2(i, j, a, b) + 0.5 * sol.t1(i, a) * sol.t1(j, b));
            }
        }
    }
    EXPECT_NE(cycle.e_corr, 0.0);
    EXPECT_NEAR(energy, cycle.e_corr, 1e-13);
    EXPECT_DOUBLE_EQ(sol.result.e_corr, cycle.e_corr);
}

TEST(SpinOrbitalSolution, AntisymmetrizesDoublesAndRepeatsOrbitalEnergies)
{
    Amplitudes amplitudes;
    const CcsdSpatialCycle cycle = amplitudes.solve();
    const CCSDSolution sol = spin_orbital_solution(cycle, amplitudes.eps, {});
    for (int i = 0; i < sol.no; ++i)
    {
        for (int j = 0; j < sol.no; ++j)
        {
            for (int a = 0; a < sol.nv; ++a)
            {
                for (int b = 0; b < sol.nv; ++b)
                {
                    EXPECT_NEAR(sol.t2(i, j, a, b), -sol.t2(j, i, a, b), 1e-15);
                    EXPECT_NEAR(sol.t2(i, j, a, b), -sol.t2(i, j, b, a), 1e-15);
                }
            }
        }
    }
    EXPECT_EQ(sol.eps_so, (std::vector<double>{-2, -1, -2, -1, 1, 2, 3, 1, 2, 3}));
    for (int i = 0; i < sol.no; ++i)
        EXPECT_DOUBLE_EQ(sol.foo(i, i), sol.eps_so[i]);
}
