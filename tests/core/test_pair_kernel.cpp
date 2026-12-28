/// @file tests/core/test_pair_kernel.cpp
/// @brief Unit tests of core/pair_kernel.h: `operator()` of the pair
///        kernels `potentials::LJKernel`, `potentials::CoulKernel` and
///        `potentials::SumKernel`, in the scalar and the CPU xsimd batch
///        instantiation (host only; the CUDA instantiation is the same
///        template).

#include <cmath>
#include <cstddef>

#include <gtest/gtest.h>
#include <xsimd/xsimd.hpp>

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/core/units.h"

using namespace ATV;
using potentials::CoulKernel;
using potentials::LJKernel;
using potentials::SumKernel;

namespace
{

LJKernel make_lj(double eps, double sigma, double cutoff)
{
    const double sr = sigma / cutoff;
    const double sr6 = std::pow(sr, 6);
    const double v_shift = 4.0 * eps * (sr6 * sr6 - sr6);
    return LJKernel{eps, sigma * sigma, cutoff * cutoff, v_shift};
}

using batch = xsimd::batch<double>;

/// Distinct r² per lane, all inside a 10 Å cutoff.
struct LaneR2
{
    alignas(batch::arch_type::alignment()) double r2v[batch::size]{};
    LaneR2()
    {
        for (std::size_t k = 0; k < batch::size; ++k)
        {
            const double r = 3.5 + 0.3 * static_cast<double>(k);
            r2v[k] = r * r;
        }
    }
};

} // namespace

// ── LJKernel ──────────────────────────────────────────────────────────────

TEST(LJKernel, CallMatchesClosedFormShiftedLJ)
{
    const double eps = 0.0104;
    const double sigma = 3.4;
    const double cutoff = 10.0;
    auto lj = make_lj(eps, sigma, cutoff);
    const double r = 3.9;
    const double r2 = r * r;

    auto c = lj.operator()<double>(r2, 0.0, 0.0);

    const double sr6 = std::pow(sigma / r, 6);
    const double sr12 = sr6 * sr6;
    const double e_ref =
        4 * eps * (sr12 - sr6) - 4 * eps * (std::pow(sigma / cutoff, 12) - std::pow(sigma / cutoff, 6));
    const double f_ref = 24 * eps * (2 * sr12 - sr6) / r2;
    EXPECT_NEAR(c.energy, e_ref, 1e-12);
    EXPECT_NEAR(c.fpair, f_ref, 1e-12);
}

TEST(LJKernel, RawKeepsResidualAgainstOpposingBond)
{
    // Rounded sigma^2 from the stationary dimer. At unit separation
    // x = 0x1.e666666666668p-2. Round 2x^2 - x once, then multiply by 24.
    const LJKernel lj{1, 0x1.8f7c526400380p-1, 2.25, 0};
    EXPECT_EQ(lj.raw(1., 0., 0.).fpair, -0x1.23d70a3d70a2cp-1);
}

TEST(LJKernel, CallIsZeroBeyondOwnCutoff)
{
    auto lj = make_lj(0.0104, 3.4, 5.0);                                     // LJ cutoff 5
    CoulKernel coul{units::UnitSystem::lj().coulomb_constant(), 0.30, 49.0}; // Coulomb cutoff 7
    const double r2 = 6.0 * 6.0;                                             // inside Coulomb, outside LJ

    auto cl = lj.operator()<double>(r2, 1.0, -1.0);
    auto cc = coul.operator()<double>(r2, 1.0, -1.0);
    EXPECT_EQ(cl.fpair, 0.0);
    EXPECT_EQ(cl.energy, 0.0);
    EXPECT_NE(cc.fpair, 0.0); // Coulomb still active at r=6 < 7
}

TEST(LJKernel, CallBatchLanesMatchScalar)
{
    auto lj = make_lj(0.0104, 3.4, 10.0);
    const LaneR2 lanes;
    const batch r2 = batch::load_aligned(lanes.r2v);
    const batch qi(1.0);
    const batch qj(-1.0);

    auto clj = lj.operator()<batch>(r2, qi, qj);

    double ljf[batch::size];
    double lje[batch::size];
    clj.fpair.store_unaligned(ljf);
    clj.energy.store_unaligned(lje);
    for (std::size_t k = 0; k < batch::size; ++k)
    {
        auto slj = lj.operator()<double>(lanes.r2v[k], 1.0, -1.0);
        EXPECT_NEAR(ljf[k], slj.fpair, 1e-12) << "lj lane " << k;
        EXPECT_NEAR(lje[k], slj.energy, 1e-12) << "lj lane " << k;
    }
}

// ── CoulKernel ────────────────────────────────────────────────────────────

TEST(CoulKernel, CallMatchesClosedFormErfcCoulomb)
{
    const double alpha = 0.30;
    const double cutoff = 10.0;
    const double qi = 1.0;
    const double qj = -1.0;
    CoulKernel coul{units::UnitSystem::lj().coulomb_constant(), alpha, cutoff * cutoff};
    const double r = 4.2;
    const double r2 = r * r;

    auto c = coul.operator()<double>(r2, qi, qj);

    const double pref = units::UnitSystem::lj().coulomb_constant() * qi * qj / r;
    const double e_ref = pref * std::erfc(alpha * r);
    const double f_ref =
        pref * (std::erfc(alpha * r) + CoulKernel::kEwaldF * (alpha * r) * std::exp(-alpha * alpha * r2)) / r2;
    EXPECT_NEAR(c.energy, e_ref, 1e-12);
    EXPECT_NEAR(c.fpair, f_ref, 1e-12);
}

TEST(CoulKernel, CallBatchLanesMatchScalar)
{
    CoulKernel coul{units::UnitSystem::lj().coulomb_constant(), 0.30, 100.0};
    const LaneR2 lanes;
    const batch r2 = batch::load_aligned(lanes.r2v);
    const batch qi(1.0);
    const batch qj(-1.0);

    auto cco = coul.operator()<batch>(r2, qi, qj);

    double cof[batch::size];
    double coe[batch::size];
    cco.fpair.store_unaligned(cof);
    cco.energy.store_unaligned(coe);
    for (std::size_t k = 0; k < batch::size; ++k)
    {
        auto sco = coul.operator()<double>(lanes.r2v[k], 1.0, -1.0);
        EXPECT_NEAR(cof[k], sco.fpair, 1e-12) << "coul lane " << k;
        EXPECT_NEAR(coe[k], sco.energy, 1e-12) << "coul lane " << k;
    }
}

// ── SumKernel ─────────────────────────────────────────────────────────────

TEST(SumKernel, CallAddsTermContributions)
{
    auto lj = make_lj(0.0104, 3.4, 10.0);
    CoulKernel coul{units::UnitSystem::lj().coulomb_constant(), 0.30, 100.0};
    SumKernel<LJKernel, CoulKernel> both{lj, coul};
    const double r2 = 4.0 * 4.0;

    auto cs = both.operator()<double>(r2, 1.0, -1.0);
    auto cl = lj.operator()<double>(r2, 1.0, -1.0);
    auto cc = coul.operator()<double>(r2, 1.0, -1.0);
    EXPECT_NEAR(cs.fpair, cl.fpair + cc.fpair, 1e-12);
    EXPECT_NEAR(cs.energy, cl.energy + cc.energy, 1e-12);
}

TEST(YukawaKernel, RawUsesAmplitudeIndependentlyOfCharge)
{
    const potentials::internal::YukawaKernel law{4, std::numbers::ln2 / 2, 4};
    const auto c = law.raw(4.0); // At r=2 the unshifted energy is 1.
    EXPECT_NEAR(c.energy, 0.75, 1e-14);
    EXPECT_NEAR(c.fpair, (1 + std::log(2.0)) / 4, 1e-14);
}

TEST(BuckKernel, RawIncludesDispersionInForce)
{
    const potentials::internal::BuckKernel law{2, 2 / std::numbers::ln2, 32, 4};
    const auto c = law.raw(4.0); // Repulsion 1, dispersion -1/2.
    EXPECT_NEAR(c.energy, 32.0 / 4096, 1e-14);
    EXPECT_NEAR(c.fpair, (std::log(2.0) - 3) / 4, 1e-14);
}

TEST(MorseKernel, RawAttractiveBranchUsesSquaredFormShift)
{
    const potentials::internal::MorseKernel law{4, std::numbers::ln2, 1, 3};
    const auto c = law.raw(4.0); // exp(-alpha*(r-r0)) = 1/2.
    EXPECT_NEAR(c.energy, -1.25, 1e-14);
    EXPECT_NEAR(c.fpair, -std::log(2.0), 1e-14);
}

TEST(BeutlerKernel, LjUsesQuadraticCouplingInBothDerivatives)
{
    const potentials::internal::BeutlerKernel law{0.5, 0.5, 2};
    const auto c = law.lj(1., 1., 4., -0.25);
    // S=9/8, dS/dλ=-1/2, g'(S)=-1792/729.
    const double v = -32.0 / 81 + 0.25;
    EXPECT_NEAR(c.energy, v / 2, 1e-14);
    EXPECT_NEAR(c.fpair, 5376.0 / 729, 1e-14);
    EXPECT_NEAR(c.derivative, v + 448.0 / 729, 1e-14);
}

TEST(BeutlerKernel, CoulombIncludesSoftDistanceChainRule)
{
    const potentials::internal::BeutlerKernel law{0.5, 3.5, 2};
    const auto c = law.coulomb(0.5, -3., 0.25);
    // S=1, dS/dλ=-3.5, g'(S)=1/2.
    EXPECT_DOUBLE_EQ(c.energy, -1.125);
    EXPECT_DOUBLE_EQ(c.fpair, -0.375);
    EXPECT_DOUBLE_EQ(c.derivative, -3.125);
}
