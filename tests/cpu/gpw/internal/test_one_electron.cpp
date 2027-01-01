/// @file tests/cpu/gpw/internal/test_one_electron.cpp
/// @brief Unit tests of cpu/gpw/internal/one_electron.h: the McMurchie-Davidson
///        overlap and kinetic integrals (primitive, contracted, shifted,
///        Γ-periodic) and the primitive Fourier overlap, against closed forms
///        and independent sums.

#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"
#include "atomiverse/cpu/gpw/internal/one_electron.h"

using ATV::cpu::gpw::GridBasisFunction;
using ATV::cpu::gpw::GridPrimitive;
using ATV::cpu::gpw::kinetic;
using ATV::cpu::gpw::overlap;
using ATV::cpu::gpw::prim_kinetic;
using ATV::cpu::gpw::prim_overlap;

namespace
{

GridPrimitive prim(double alpha, double cx, double cy, double cz, int lx, int ly, int lz, double coeff = 1.0)
{
    GridPrimitive p;
    p.alpha = alpha;
    p.center[0] = cx;
    p.center[1] = cy;
    p.center[2] = cz;
    p.l[0] = lx;
    p.l[1] = ly;
    p.l[2] = lz;
    p.coeff = coeff;
    return p;
}

double dist2(const GridPrimitive& a, const GridPrimitive& b)
{
    double d = 0.0;
    for (int k = 0; k < 3; ++k)
        d += (a.center[k] - b.center[k]) * (a.center[k] - b.center[k]);
    return d;
}

/// @brief A pair of contracted functions in a slab-class periodic cell: many
///        images along z (m_z=4 → 9 live z slots × planar), with a reach that
///        keeps essentially all 5×5×9 = 225 images live.
struct PeriodicPair
{
    GridBasisFunction a;
    GridBasisFunction b;
    double L[3] = {6.0, 6.0, 4.0};
    int m[3] = {2, 2, 4};
    double reach = 40.0;
};

/// @brief Multi-primitive pure-s pair (m large enough that live images ≥
///        native SIMD width on typical hosts).
PeriodicPair pure_s_periodic_pair()
{
    PeriodicPair c;
    c.a = {prim(0.50, 0, 0, 0, 0, 0, 0, 0.40), prim(1.20, 0, 0, 0, 0, 0, 0, 0.60)};
    c.b = {prim(0.70, 0.4, 0.1, -0.2, 0, 0, 0, 0.55), prim(1.80, 0.4, 0.1, -0.2, 0, 0, 0, 0.45)};
    return c;
}

/// @brief Mixed-angular (p/d) pair: exercises the image-axis Hermite xsimd.
PeriodicPair mixed_angular_periodic_pair()
{
    PeriodicPair c;
    c.a = {
        prim(0.55, 0.0, 0.0, 0.0, 1, 0, 0, 0.40),
        prim(0.55, 0.0, 0.0, 0.0, 0, 1, 0, 0.35),
        prim(0.55, 0.0, 0.0, 0.0, 0, 0, 1, 0.30),
        prim(1.40, 0.0, 0.0, 0.0, 1, 0, 0, 0.25),
    };
    c.b = {
        prim(0.70, 0.8, -0.2, 0.3, 1, 0, 0, 0.45),
        prim(0.70, 0.8, -0.2, 0.3, 0, 1, 0, 0.40),
        prim(0.70, 0.8, -0.2, 0.3, 0, 0, 1, 0.35),
        prim(1.90, 0.8, -0.2, 0.3, 0, 1, 1, 0.20),
    };
    return c;
}

} // namespace

// s-s overlap closed form.
TEST(OneElectron, PrimOverlapMatchesSsClosedForm)
{
    GridPrimitive a = prim(0.8, 0, 0, 0, 0, 0, 0);
    GridPrimitive b = prim(1.3, 1.1, -0.4, 0.6, 0, 0, 0);
    const double p = a.alpha + b.alpha;
    const double mu = a.alpha * b.alpha / p;
    const double expected = std::pow(M_PI / p, 1.5) * std::exp(-mu * dist2(a, b));
    EXPECT_NEAR(prim_overlap(a, b), expected, 1e-13 * std::abs(expected));
}

// s-s kinetic closed form: T = mu(3 - 2 mu R^2)(pi/p)^{3/2} exp(-mu R^2).
TEST(OneElectron, PrimKineticMatchesSsClosedForm)
{
    GridPrimitive a = prim(0.8, 0, 0, 0, 0, 0, 0);
    GridPrimitive b = prim(1.3, 1.1, -0.4, 0.6, 0, 0, 0);
    const double p = a.alpha + b.alpha;
    const double mu = a.alpha * b.alpha / p;
    const double R2 = dist2(a, b);
    const double expected = mu * (3.0 - 2.0 * mu * R2) * std::pow(M_PI / p, 1.5) * std::exp(-mu * R2);
    EXPECT_NEAR(prim_kinetic(a, b), expected, 1e-13 * std::abs(expected));
}

// Same-center p_x self-overlap: <x|x> = (1/(4 alpha)) (pi/(2 alpha))^{3/2}.
// (The physically correct second moment; a factor 1/(4 alpha), not 1/(2 alpha).)
TEST(OneElectron, PrimOverlapMatchesPxSecondMoment)
{
    const double alpha = 0.9;
    GridPrimitive px = prim(alpha, 0, 0, 0, 1, 0, 0);
    const double expected = (1.0 / (4.0 * alpha)) * std::pow(M_PI / (2.0 * alpha), 1.5);
    EXPECT_NEAR(prim_overlap(px, px), expected, 1e-13 * std::abs(expected));
    // Orthogonality: p_x and p_y on the same center do not overlap.
    GridPrimitive py = prim(alpha, 0, 0, 0, 0, 1, 0);
    EXPECT_NEAR(prim_overlap(px, py), 0.0, 1e-14);
}

// Symmetry of S for p/d and d/d primitives; d functions finite and positive.
TEST(OneElectron, PrimOverlapIsSymmetricAndFinite)
{
    GridPrimitive a = prim(0.7, 0.2, 0.0, 0.0, 1, 0, 0);
    GridPrimitive b = prim(1.1, -0.5, 0.3, 0.1, 0, 1, 1);
    EXPECT_NEAR(prim_overlap(a, b), prim_overlap(b, a), 1e-13);

    GridPrimitive dxx = prim(0.85, 0, 0, 0, 2, 0, 0);
    GridPrimitive dxy = prim(0.85, 0.3, 0.2, 0.0, 1, 1, 0);
    EXPECT_TRUE(std::isfinite(prim_overlap(dxx, dxy)));
    EXPECT_NEAR(prim_overlap(dxx, dxy), prim_overlap(dxy, dxx), 1e-13);
    EXPECT_GT(prim_overlap(dxx, dxx), 0.0);
}

// Symmetry of T for p/d primitives; d functions finite.
TEST(OneElectron, PrimKineticIsSymmetricAndFinite)
{
    GridPrimitive a = prim(0.7, 0.2, 0.0, 0.0, 1, 0, 0);
    GridPrimitive b = prim(1.1, -0.5, 0.3, 0.1, 0, 1, 1);
    EXPECT_NEAR(prim_kinetic(a, b), prim_kinetic(b, a), 1e-13);

    GridPrimitive dxx = prim(0.85, 0, 0, 0, 2, 0, 0);
    GridPrimitive dxy = prim(0.85, 0.3, 0.2, 0.0, 1, 1, 0);
    EXPECT_TRUE(std::isfinite(prim_kinetic(dxx, dxy)));
}

// Contracted overlap is the double sum over primitive pairs.
TEST(OneElectron, OverlapIsSumOfPrimitiveOverlaps)
{
    GridBasisFunction a = {prim(0.6, 0, 0, 0, 0, 0, 0, 0.4), prim(1.8, 0, 0, 0, 0, 0, 0, 0.7)};
    GridBasisFunction b = {prim(0.9, 0.8, 0, 0, 0, 0, 0, 0.5)};
    double manual = 0.0;
    for (const auto& pa : a)
    {
        for (const auto& pb : b)
            manual += prim_overlap(pa, pb);
    }
    EXPECT_NEAR(overlap(a, b), manual, 1e-14 * std::max(1.0, std::abs(manual)));
    EXPECT_GT(overlap(a, a), 0.0);
}

// Multi-prim pure-s contracted S (SIMD monom-pair path when na·nb ≥ batch).
// Closed form: S = Σ_pq c_p c_q (π/p)^{3/2} exp(-μ R²), T = μ(3−2μR²)S_pq.
// 4×4 monoms → 16 pairs (fills ≥1 AVX2/AVX-512 lane of doubles).
TEST(OneElectron, OverlapMatchesContractedSsClosedForm)
{
    GridBasisFunction a = {prim(0.30, 0, 0, 0, 0, 0, 0, 0.21), prim(0.80, 0, 0, 0, 0, 0, 0, 0.35),
                           prim(1.50, 0, 0, 0, 0, 0, 0, 0.40), prim(3.20, 0, 0, 0, 0, 0, 0, 0.28)};
    GridBasisFunction b = {prim(0.40, 1.2, -0.3, 0.5, 0, 0, 0, 0.18), prim(0.95, 1.2, -0.3, 0.5, 0, 0, 0, 0.33),
                           prim(1.90, 1.2, -0.3, 0.5, 0, 0, 0, 0.37), prim(4.00, 1.2, -0.3, 0.5, 0, 0, 0, 0.25)};
    double s_ref = 0.0;
    for (const auto& pa : a)
    {
        for (const auto& pb : b)
        {
            const double p = pa.alpha + pb.alpha;
            const double mu = pa.alpha * pb.alpha / p;
            const double R2 = dist2(pa, pb);
            s_ref += pa.coeff * pb.coeff * std::pow(M_PI / p, 1.5) * std::exp(-mu * R2);
        }
    }
    EXPECT_NEAR(overlap(a, b), s_ref, 1e-13 * std::max(1.0, std::abs(s_ref)));
}

// Same contracted pure-s pair as above, kinetic: T = Σ_pq μ(3−2μR²)S_pq.
TEST(OneElectron, KineticMatchesContractedSsClosedForm)
{
    GridBasisFunction a = {prim(0.30, 0, 0, 0, 0, 0, 0, 0.21), prim(0.80, 0, 0, 0, 0, 0, 0, 0.35),
                           prim(1.50, 0, 0, 0, 0, 0, 0, 0.40), prim(3.20, 0, 0, 0, 0, 0, 0, 0.28)};
    GridBasisFunction b = {prim(0.40, 1.2, -0.3, 0.5, 0, 0, 0, 0.18), prim(0.95, 1.2, -0.3, 0.5, 0, 0, 0, 0.33),
                           prim(1.90, 1.2, -0.3, 0.5, 0, 0, 0, 0.37), prim(4.00, 1.2, -0.3, 0.5, 0, 0, 0, 0.25)};
    double t_ref = 0.0;
    for (const auto& pa : a)
    {
        for (const auto& pb : b)
        {
            const double p = pa.alpha + pb.alpha;
            const double mu = pa.alpha * pb.alpha / p;
            const double R2 = dist2(pa, pb);
            const double S = pa.coeff * pb.coeff * std::pow(M_PI / p, 1.5) * std::exp(-mu * R2);
            t_ref += mu * (3.0 - 2.0 * mu * R2) * S;
        }
    }
    EXPECT_NEAR(kinetic(a, b), t_ref, 1e-13 * std::max(1.0, std::abs(t_ref)));

    // Kinetic energy of a contracted function with itself is positive.
    GridBasisFunction c = {prim(0.6, 0, 0, 0, 0, 0, 0, 0.4), prim(1.8, 0, 0, 0, 0, 0, 0, 0.7)};
    EXPECT_GT(kinetic(c, c), 0.0);
}

// Fused Γ periodic S+T matches the lattice sum of closed-form pure-s pairs.
TEST(OneElectron, ContractedSTPeriodicMatchesPureSImageSum)
{
    using ATV::cpu::gpw::contracted_ST_periodic;
    const PeriodicPair c = pure_s_periodic_pair();

    double s_fused = 0.0;
    double t_fused = 0.0;
    contracted_ST_periodic(c.a, c.b, c.L, c.m, c.reach, s_fused, t_fused);

    double s_ref = 0.0;
    double t_ref = 0.0;
    for (int tx = -c.m[0]; tx <= c.m[0]; ++tx)
    {
        for (int ty = -c.m[1]; ty <= c.m[1]; ++ty)
        {
            for (int tz = -c.m[2]; tz <= c.m[2]; ++tz)
            {
                for (const auto& pa : c.a)
                {
                    for (const auto& pb : c.b)
                    {
                        GridPrimitive bT = pb;
                        bT.center[0] = pb.center[0] + tx * c.L[0];
                        bT.center[1] = pb.center[1] + ty * c.L[1];
                        bT.center[2] = pb.center[2] + tz * c.L[2];
                        const double p = pa.alpha + pb.alpha;
                        const double mu = pa.alpha * pb.alpha / p;
                        const double R2 = dist2(pa, bT);
                        const double S = pa.coeff * pb.coeff * std::pow(M_PI / p, 1.5) * std::exp(-mu * R2);
                        s_ref += S;
                        t_ref += mu * (3.0 - 2.0 * mu * R2) * S;
                    }
                }
            }
        }
    }

    EXPECT_NEAR(s_fused, s_ref, 1e-12 * std::max(1.0, std::abs(s_ref)));
    EXPECT_NEAR(t_fused, t_ref, 1e-12 * std::max(1.0, std::abs(t_ref)));
}

TEST(OneElectron, PrimOverlapRejectsAnAngularPowerBeyondTheTable)
{
    const GridPrimitive high = prim(0.8, 0, 0, 0, 9, 0, 0);
    EXPECT_THROW((void)prim_overlap(high, high), std::invalid_argument);
}

// Mixed-angular (p/d) fused Γ periodic S+T vs independent prim_ST image sum.
TEST(OneElectron, ContractedSTPeriodicMatchesMixedAngularPrimImageSum)
{
    using ATV::cpu::gpw::contracted_ST_periodic;
    const PeriodicPair c = mixed_angular_periodic_pair();

    double s_fused = 0.0;
    double t_fused = 0.0;
    contracted_ST_periodic(c.a, c.b, c.L, c.m, c.reach, s_fused, t_fused);

    double s_ref = 0.0;
    double t_ref = 0.0;
    for (int tx = -c.m[0]; tx <= c.m[0]; ++tx)
    {
        for (int ty = -c.m[1]; ty <= c.m[1]; ++ty)
        {
            for (int tz = -c.m[2]; tz <= c.m[2]; ++tz)
            {
                for (const auto& pa : c.a)
                {
                    for (const auto& pb : c.b)
                    {
                        GridPrimitive bT = pb;
                        bT.center[0] = pb.center[0] + tx * c.L[0];
                        bT.center[1] = pb.center[1] + ty * c.L[1];
                        bT.center[2] = pb.center[2] + tz * c.L[2];
                        s_ref += prim_overlap(pa, bT);
                        t_ref += prim_kinetic(pa, bT);
                    }
                }
            }
        }
    }

    EXPECT_NEAR(s_fused, s_ref, 1e-11 * std::max(1.0, std::abs(s_ref)));
    EXPECT_NEAR(t_fused, t_ref, 1e-11 * std::max(1.0, std::abs(t_ref)));
}

// The public periodic overlap shares the fused image sweep.
TEST(OneElectron, OverlapPeriodicEqualsFusedImageSweep)
{
    using ATV::cpu::gpw::contracted_ST_periodic;
    for (const PeriodicPair& c : {pure_s_periodic_pair(), mixed_angular_periodic_pair()})
    {
        double s_fused = 0.0;
        double t_fused = 0.0;
        contracted_ST_periodic(c.a, c.b, c.L, c.m, c.reach, s_fused, t_fused);
        EXPECT_NEAR(overlap(c.a, c.b, c.L, c.m, c.reach), s_fused, 1e-14);
    }
}

// The public periodic kinetic shares the fused image sweep.
TEST(OneElectron, KineticPeriodicEqualsFusedImageSweep)
{
    using ATV::cpu::gpw::contracted_ST_periodic;
    for (const PeriodicPair& c : {pure_s_periodic_pair(), mixed_angular_periodic_pair()})
    {
        double s_fused = 0.0;
        double t_fused = 0.0;
        contracted_ST_periodic(c.a, c.b, c.L, c.m, c.reach, s_fused, t_fused);
        EXPECT_NEAR(kinetic(c.a, c.b, c.L, c.m, c.reach), t_fused, 1e-14);
    }
}

// Non-periodic mixed-angular contracted ST still matches prim double-sum.
TEST(OneElectron, ContractedSTShiftMatchesMixedAngularPrimDoubleSum)
{
    using ATV::cpu::gpw::contracted_ST_shift;
    GridBasisFunction a = {prim(0.80, 0, 0, 0, 1, 0, 0, 0.5), prim(0.80, 0, 0, 0, 0, 1, 0, 0.4)};
    GridBasisFunction b = {prim(1.10, 0.6, 0.1, -0.2, 0, 0, 1, 0.6), prim(1.10, 0.6, 0.1, -0.2, 1, 0, 0, 0.3)};
    const double T0[3] = {0.0, 0.0, 0.0};
    double s = 0.0;
    double t = 0.0;
    contracted_ST_shift(a, b, T0, s, t);
    double s_ref = 0.0;
    double t_ref = 0.0;
    for (const auto& pa : a)
    {
        for (const auto& pb : b)
        {
            s_ref += prim_overlap(pa, pb);
            t_ref += prim_kinetic(pa, pb);
        }
    }
    EXPECT_NEAR(s, s_ref, 1e-13 * std::max(1.0, std::abs(s_ref)));
    EXPECT_NEAR(t, t_ref, 1e-13 * std::max(1.0, std::abs(t_ref)));
}

// The Gaussian characteristic function is
// F_ss(q) = c_a c_b (π/p)^(3/2) exp[−μ|A−B|²−|q|²/(4p)−iq·P].
// These closed-form tests differentiate that function analytically; they do
// not duplicate the Hermite-table implementation.
TEST(OneElectron, PrimOverlapFourierMatchesSsCharacteristicFunction)
{
    using ATV::cpu::gpw::prim_overlap_fourier;
    const auto a = prim(0.8, 0.2, -0.3, 0.5, 0, 0, 0, -0.7);
    const auto b = prim(1.3, -0.6, 0.4, 0.1, 0, 0, 0, 1.2);
    const double q[3] = {0.7, -0.45, 0.3};
    const double p = a.alpha + b.alpha;
    const double mu = a.alpha * b.alpha / p;
    double phase = 0.0;
    double q2 = 0.0;
    for (int d = 0; d < 3; ++d)
    {
        phase += q[d] * (a.alpha * a.center[d] + b.alpha * b.center[d]) / p;
        q2 += q[d] * q[d];
    }
    const auto want = a.coeff * b.coeff * std::pow(M_PI / p, 1.5) * std::exp(-mu * dist2(a, b) - q2 / (4.0 * p)) *
                      std::complex<double>{std::cos(phase), -std::sin(phase)};
    EXPECT_NEAR(std::abs(prim_overlap_fourier(a, b, q) - want), 0.0, 2e-13);
}

// Odd products can have zero overlap at q=0 and a nonzero Fourier overlap.
// ∫ x exp(−p r²−iq·r) d³r = −iq_x/(2p) F_ss(q).
// ∫ x³ exp(...) d³r = i[q_x³/(8p³)−3q_x/(4p²)] F_ss(q).
TEST(OneElectron, PrimOverlapFourierRetainsImaginaryPartOfOddProducts)
{
    using ATV::cpu::gpw::prim_overlap_fourier;
    const double alpha = 0.7;
    const double beta = 1.1;
    const double p = alpha + beta;
    const double q[3] = {0.9, -0.6, 0.35};
    const double q2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    const double fss = std::pow(M_PI / p, 1.5) * std::exp(-q2 / (4.0 * p));
    const auto s = prim(alpha, 0, 0, 0, 0, 0, 0);
    const auto px = prim(beta, 0, 0, 0, 1, 0, 0);
    const auto dxx = prim(alpha, 0, 0, 0, 2, 0, 0);
    EXPECT_DOUBLE_EQ(prim_overlap(s, px), 0.0);
    EXPECT_DOUBLE_EQ(prim_overlap(dxx, px), 0.0);
    const std::complex<double> want_sp{0.0, -q[0] / (2.0 * p) * fss};
    const std::complex<double> want_dp{0.0,
                                       (q[0] * q[0] * q[0] / (8.0 * p * p * p) - 3.0 * q[0] / (4.0 * p * p)) * fss};
    EXPECT_NEAR(std::abs(prim_overlap_fourier(s, px, q) - want_sp), 0.0, 2e-13);
    EXPECT_NEAR(std::abs(prim_overlap_fourier(dxx, px, q) - want_dp), 0.0, 2e-13);
}

// Same-center even moments, with nonzero q in every Cartesian direction:
// m2(q)=1/(2p)−q²/(4p²),
// m4(q)=3/(4p²)−3q²/(4p³)+q⁴/(16p⁴).
// An S(q=0)*form-factor approximation misses the q-dependent terms.
TEST(OneElectron, PrimOverlapFourierMatchesSameCenterPAndDMoments)
{
    using ATV::cpu::gpw::prim_overlap_fourier;
    const double alpha = 0.7;
    const double beta = 1.1;
    const double p = alpha + beta;
    const double center[3] = {0.3, -0.2, 0.4};
    const double q[3] = {0.9, -0.6, 0.35};
    const double q2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    const double phase = q[0] * center[0] + q[1] * center[1] + q[2] * center[2];
    const auto fss = -0.7 * 0.4 * std::pow(M_PI / p, 1.5) * std::exp(-q2 / (4.0 * p)) *
                     std::complex<double>{std::cos(phase), -std::sin(phase)};
    const double m2x = 1.0 / (2.0 * p) - q[0] * q[0] / (4.0 * p * p);
    const double m2y = 1.0 / (2.0 * p) - q[1] * q[1] / (4.0 * p * p);
    const double m4x =
        3.0 / (4.0 * p * p) - 3.0 * q[0] * q[0] / (4.0 * p * p * p) + std::pow(q[0], 4) / (16.0 * p * p * p * p);
    const auto s = prim(alpha, center[0], center[1], center[2], 0, 0, 0, -0.7);
    const auto px = prim(alpha, center[0], center[1], center[2], 1, 0, 0, -0.7);
    const auto px_b = prim(beta, center[0], center[1], center[2], 1, 0, 0, 0.4);
    const auto dxx = prim(alpha, center[0], center[1], center[2], 2, 0, 0, -0.7);
    const auto dxx_b = prim(beta, center[0], center[1], center[2], 2, 0, 0, 0.4);
    const auto dxy = prim(alpha, center[0], center[1], center[2], 1, 1, 0, -0.7);
    const auto dxy_b = prim(beta, center[0], center[1], center[2], 1, 1, 0, 0.4);
    EXPECT_NEAR(std::abs(prim_overlap_fourier(s, dxx_b, q) - fss * m2x), 0.0, 2e-13);
    EXPECT_NEAR(std::abs(prim_overlap_fourier(px, px_b, q) - fss * m2x), 0.0, 2e-13);
    EXPECT_NEAR(std::abs(prim_overlap_fourier(dxx, dxx_b, q) - fss * m4x), 0.0, 2e-13);
    EXPECT_NEAR(std::abs(prim_overlap_fourier(dxy, dxy_b, q) - fss * m2x * m2y), 0.0, 2e-13);
}

// For displaced centers, completing the square gives a complex mean
// z=P−iq/(2p) and variance v=1/(2p). The x-only p(A)*d(B) polynomial
// has expectation (z−A)(z−B)²+v[(z−A)+2(z−B)].
TEST(OneElectron, PrimOverlapFourierMatchesSeparatedPdClosedForm)
{
    using ATV::cpu::gpw::prim_overlap_fourier;
    const auto a = prim(0.8, 0.2, -0.3, 0.5, 1, 0, 0, -0.7);
    const auto b = prim(1.3, -0.6, 0.4, 0.1, 2, 0, 0, 1.2);
    const double q[3] = {0.7, -0.45, 0.3};
    const double p = a.alpha + b.alpha;
    const double mu = a.alpha * b.alpha / p;
    double phase = 0.0;
    double q2 = 0.0;
    for (int d = 0; d < 3; ++d)
    {
        phase += q[d] * (a.alpha * a.center[d] + b.alpha * b.center[d]) / p;
        q2 += q[d] * q[d];
    }
    const auto fss = a.coeff * b.coeff * std::pow(M_PI / p, 1.5) * std::exp(-mu * dist2(a, b) - q2 / (4.0 * p)) *
                     std::complex<double>{std::cos(phase), -std::sin(phase)};
    const double P = (a.alpha * a.center[0] + b.alpha * b.center[0]) / p;
    const std::complex<double> za{P - a.center[0], -q[0] / (2.0 * p)};
    const std::complex<double> zb{P - b.center[0], -q[0] / (2.0 * p)};
    const auto want = fss * (za * zb * zb + (za + 2.0 * zb) / (2.0 * p));
    EXPECT_NEAR(std::abs(prim_overlap_fourier(a, b, q) - want), 0.0, 2e-13);
}

TEST(OneElectron, PrimOverlapFourierReducesToOverlapAtZeroAndConjugatesUnderNegation)
{
    using ATV::cpu::gpw::prim_overlap_fourier;
    const std::array<std::array<int, 3>, 10> powers{
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}}};
    const double zero[3] = {0, 0, 0};
    const double q[3] = {0.9, -0.6, 0.35};
    const double minus_q[3] = {-q[0], -q[1], -q[2]};
    for (const auto& la : powers)
    {
        for (const auto& lb : powers)
        {
            const auto a = prim(0.8, 0.2, -0.3, 0.5, la[0], la[1], la[2], -0.7);
            const auto b = prim(1.3, -0.6, 0.4, 0.1, lb[0], lb[1], lb[2], 1.2);
            const auto f0 = prim_overlap_fourier(a, b, zero);
            EXPECT_NEAR(f0.real(), prim_overlap(a, b), 2e-13);
            EXPECT_DOUBLE_EQ(f0.imag(), 0.0);
            const auto fq = prim_overlap_fourier(a, b, q);
            EXPECT_NEAR(std::abs(prim_overlap_fourier(a, b, minus_q) - std::conj(fq)), 0.0, 2e-13);
            EXPECT_NEAR(std::abs(prim_overlap_fourier(b, a, q) - fq), 0.0, 2e-13);
        }
    }
}

TEST(OneElectron, PrimOverlapFourierRejectsInvalidPrimitiveDomain)
{
    using ATV::cpu::gpw::prim_overlap_fourier;
    const double q[3] = {0.2, 0.3, -0.4};
    auto a = prim(0.8, 0, 0, 0, 0, 0, 0);
    const auto b = prim(1.1, 0, 0, 0, 0, 0, 0);
    a.alpha = -0.8;
    EXPECT_THROW(prim_overlap_fourier(a, b, q), std::invalid_argument);
    a.alpha = 0.8;
    a.l[0] = 9;
    EXPECT_THROW(prim_overlap_fourier(a, b, q), std::invalid_argument);
    a.l[0] = -1;
    EXPECT_THROW(prim_overlap_fourier(a, b, q), std::invalid_argument);
}

// Separate rows call the shared Fourier kernel concurrently during Berry /
// Wannier assembly. Different exponents, centers and angular powers exercise
// the per-thread Hermite geometry keys against closed characteristic moments.
TEST(OneElectron, PrimOverlapFourierMatchesClosedMomentsUnderConcurrentCalls)
{
    using ATV::cpu::gpw::prim_overlap_fourier;
    constexpr int count = 96;
    std::array<GridPrimitive, count> a;
    std::array<GridPrimitive, count> b;
    std::array<std::array<double, 3>, count> q{};
    std::array<std::complex<double>, count> got;
    std::array<std::complex<double>, count> want;
    for (int n = 0; n < count; ++n)
    {
        const double alpha = 0.5 + 0.01 * n;
        const double beta = 0.8 + 0.005 * n;
        const double p = alpha + beta;
        const double center[3] = {0.01 * n, -0.02 * n, 0.03 * n};
        const int lx = n % 3 == 0 ? 0 : 1;
        const int ly = n % 3 == 2 ? 1 : 0;
        a[n] = prim(alpha, center[0], center[1], center[2], lx, ly, 0, 0.7);
        b[n] = prim(beta, center[0], center[1], center[2], lx, ly, 0, -0.4);
        q[n] = {0.2 + 0.001 * n, -0.3 + 0.003 * n, 0.4};
        const double phase = q[n][0] * center[0] + q[n][1] * center[1] + q[n][2] * center[2];
        const double q2 = q[n][0] * q[n][0] + q[n][1] * q[n][1] + q[n][2] * q[n][2];
        want[n] = -0.28 * std::pow(M_PI / p, 1.5) * std::exp(-q2 / (4.0 * p)) *
                  std::complex<double>{std::cos(phase), -std::sin(phase)};
        if (lx)
            want[n] *= 1.0 / (2.0 * p) - q[n][0] * q[n][0] / (4.0 * p * p);
        if (ly)
            want[n] *= 1.0 / (2.0 * p) - q[n][1] * q[n][1] / (4.0 * p * p);
    }
#pragma omp parallel for num_threads(4) schedule(dynamic, 1)
    for (int n = 0; n < count; ++n)
        got[n] = prim_overlap_fourier(a[n], b[n], q[n].data());
    for (int n = 0; n < count; ++n)
        EXPECT_NEAR(std::abs(got[n] - want[n]), 0.0, 2e-13) << "row " << n;
}

// For a colocated s pair, radial integration gives
// -4 pi integral r exp(-p r^2) erfc(sqrt(alpha) r) dr
// = -2 pi / p (1 - sqrt(alpha/(p + alpha))).
TEST(OneElectron, ScreenedAttractionMatchesCoincidentSIntegral)
{
    const auto a = prim(0.75, 1, 2, 3, 0, 0, 0, 2);
    const auto b = prim(1.25, 1, 2, 3, 0, 0, 0, -0.25);
    const double expected = 0.5 * std::numbers::pi * (1.0 - 1.0 / std::numbers::sqrt2);
    EXPECT_NEAR(ATV::cpu::gpw::internal::screened_attraction(a, b, a.center, 0.5), expected, 2e-14);
}

// The product of two displaced s Gaussians with equal exponents is centered
// midway. Its point and Gaussian potentials there differ by two erf terms.
TEST(OneElectron, ScreenedAttractionMatchesDisplacedSIntegral)
{
    const auto a = prim(0.5, -1, 0, 0, 0, 0, 0);
    const auto b = prim(0.5, 1, 0, 0, 0, 0, 0);
    const double center[3] = {0, 0, 1};
    const double expected =
        std::pow(std::numbers::pi, 1.5) * std::exp(-1.0) * (std::erf(std::sqrt(2.0 / 3)) - std::erf(1.0));
    EXPECT_NEAR(ATV::cpu::gpw::internal::screened_attraction(a, b, center, 0.5), expected, 2e-14);
}

// A coincident px pair inserts x^2, giving -1/3 of the derivative of
// the s integral with respect to p. Here p = alpha = 2.
TEST(OneElectron, ScreenedAttractionMatchesCartesianSecondMoment)
{
    const auto a = prim(1, 0, 0, 0, 1, 0, 0);
    const double expected = -std::numbers::pi / 6 * (1.0 - 1.25 / std::numbers::sqrt2);
    EXPECT_NEAR(ATV::cpu::gpw::internal::screened_attraction(a, a, a.center, 0.5), expected, 2e-14);
}

TEST(OneElectron, ScreenedAttractionRejectsZeroWidth)
{
    const auto a = prim(1, 0, 0, 0, 0, 0, 0);
    EXPECT_THROW(ATV::cpu::gpw::internal::screened_attraction(a, a, a.center, 0), std::invalid_argument);
}

// CP2K 2026.2, GAPW PBE FORCE_PAW, DZVP-ALL/ALL, EPS_DEFAULT 1e-12,
// one atom at (5,5,5) angstrom in a periodic 10 angstrom cube. AO_MATRICES
// OVERLAP MATRIX and CORE HAMILTONIAN MATRIX, entries (1s,2s) and (1s,1s).
// For these tight products the nearest periodic image contributes < 1e-30.
// Compare in the reference's unit-normalized orbital convention.
TEST(OneElectron, ScreenedAttractionRecoversAllElectronCoreMatrix)
{
    const double center[3] = {};
    struct Pin
    {
        molrs::Element element;
        double s12;
        double h11;
        double h12;
    };
    constexpr Pin pins[] = {
        {molrs::Element::C, 0.26445359880006, -5.64297008419662, -1.75846050625953},
        {molrs::Element::O, 0.27587113791075, -9.01924810370832, -3.27546487923890},
    };
    for (const auto& pin : pins)
    {
        const ATV::cpu::gpw::internal::GpwAtom atom(center, pin.element);
        const auto& a = atom.basis.at(0);
        const auto& b = atom.basis.at(1);
        const double aa = overlap(a, a);
        const double ab = std::sqrt(aa * overlap(b, b));
        const double v11 = ATV::cpu::gpw::internal::screened_attraction(a, a, center, atom.rloc);
        const double v12 = ATV::cpu::gpw::internal::screened_attraction(a, b, center, atom.rloc);
        EXPECT_NEAR(overlap(a, b) / ab, pin.s12, 1e-12);
        EXPECT_NEAR((kinetic(a, a) + atom.z_val * v11) / aa, pin.h11, 1e-9);
        EXPECT_NEAR((kinetic(a, b) + atom.z_val * v12) / ab, pin.h12, 1e-9);
    }
}

// Only the origin survives screening. Each pair contributes the integral
// of exp(-2 r²), with kinetic energy 3/2 times the overlap.
TEST(OneElectron, ContractedSTPeriodicIncludesEveryPairAcrossPackBoundary)
{
    const double cell[3] = {20, 20, 20};
    const int images[3] = {1, 1, 1};
    for (const int n : {8, 9})
    {
        const GridBasisFunction orbital(n, prim(1, 0, 0, 0, 0, 0, 0));
        double overlap_sum = 0;
        double kinetic_sum = 0;
        ATV::cpu::gpw::contracted_ST_periodic(orbital, orbital, cell, images, 1, overlap_sum, kinetic_sum);
        const double expected = n * n * std::pow(M_PI / 2, 1.5);
        EXPECT_NEAR(overlap_sum, expected, 1e-12);
        EXPECT_NEAR(kinetic_sum, 1.5 * expected, 1e-12);
    }
}

// For x exp(-r²) translated along z, the Gaussian x² moment gives S(R)
// = (π/2)^(3/2) exp(-R²/2) / 4. Applying -∇²/2 gives T(R) = (5-R²) S(R) / 2.
// Split either orbital into equal weights across 17 live images.
TEST(OneElectron, ContractedSTPeriodicRetainsRepeatedAngularExponents)
{
    const double cell[3] = {20, 20, 2};
    const int images[3] = {0, 0, 8};
    double expected_s = 0;
    double expected_t = 0;
    for (int iz = -images[2]; iz <= images[2]; ++iz)
    {
        const double z = iz * cell[2];
        const double s = std::pow(M_PI / 2, 1.5) * std::exp(-0.5 * z * z) / 4;
        expected_s += s;
        expected_t += (2.5 - 0.5 * z * z) * s;
    }

    const GridBasisFunction single{prim(1, 0, 0, 0, 1, 0, 0)};
    for (const int n : {1, 64, 65})
    {
        const GridBasisFunction split(n, prim(1, 0, 0, 0, 1, 0, 0, 1.0 / n));
        for (const bool split_left : {true, false})
        {
            double s = 0;
            double t = 0;
            ATV::cpu::gpw::contracted_ST_periodic(split_left ? split : single, split_left ? single : split, cell,
                                                  images, 16, s, t);
            EXPECT_NEAR(s, expected_s, 1e-12) << n << " terms, split_left=" << split_left;
            EXPECT_NEAR(t, expected_t, 1e-12) << n << " terms, split_left=" << split_left;
        }
    }
}
