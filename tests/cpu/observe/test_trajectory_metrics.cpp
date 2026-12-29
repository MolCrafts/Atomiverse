/// @file tests/cpu/observe/test_trajectory_metrics.cpp
/// @brief Unit tests of the molpy trajectory-analysis wrappers of
///        cpu/observe/trajectory_metrics.h (`cpu::compute::MSD`, `VACF`,
///        `CorrelatorAccumulator`, `LinearFit`, `RDF`, `RDFAccumulator`):
///        accumulator -> push -> finish (molpy has no batch form).
///
/// All analysis math is in molpy; these tests pin that the ATV wrappers
/// configure molpy, pack frames (blocked x|y|z), forward lag times and fit
/// windows unchanged, and translate molpy refusals into exceptions without
/// changing the accumulator state.

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/observe/trajectory_metrics.h"

using ATV::cpu::compute::LinearFit;
using ATV::cpu::compute::MSD;
using ATV::cpu::compute::MsdOrigins;
using ATV::cpu::compute::RDF;
using ATV::cpu::compute::VACF;

namespace
{

// Two atoms with known linear displacement: atom 0 moves +a per frame along x,
// atom 1 moves +b per frame along y. One frame, blocked x|y|z.
std::vector<double> ballistic_frame(double a, double b, int t) { return {a * t, 0.0, 0.0, b * t, 0.0, 0.0}; }

// The MSD curve of `n_frames` ballistic frames `dt` apart.
ATV::cpu::compute::TimeCorrelation ballistic_curve(const MSD& msd, double a, double b, int n_frames, double dt)
{
    auto acc = msd.accumulator();
    for (int t = 0; t < n_frames; ++t)
        acc.push(ballistic_frame(a, b, t), dt);
    return acc.finish();
}

} // namespace

// ── MSD ──────────────────────────────────────────────────────────────

// MSD(t) = <|r(τ+t) - r(τ)|^2>_i = ((a t)^2 + (b t)^2) / 2 = t^2 (a^2+b^2)/2.
// Constant velocities make every origin equivalent, so the frame-0 estimator
// (LAMMPS `compute msd`) and the all-origins (windowed) estimator agree.
// The cell overload gives the same curve: one atom displaced by 1 Å between
// two frames has MSD(1) = 1 Å² at lag times 0 and dt.
TEST(MSD, AccumulatorMeasuresBallisticDisplacementForEveryOriginMode)
{
    const double a = 1.0;
    const double b = 2.0;
    const double dt = 0.5;
    const int n_frames = 4;
    const int max_lag = n_frames - 1;

    for (const MsdOrigins origins : {MsdOrigins::First, MsdOrigins::All})
    {
        const auto curve = ballistic_curve(MSD{max_lag, origins}, a, b, n_frames, dt);
        const std::vector<double> msd = curve.values();
        const std::vector<double> lag = curve.lag_times();
        ASSERT_EQ(msd.size(), static_cast<std::size_t>(max_lag + 1));
        ASSERT_EQ(lag.size(), msd.size());
        for (int t = 0; t <= max_lag; ++t)
        {
            const double expected = static_cast<double>(t) * t * (a * a + b * b) / 2.0;
            EXPECT_NEAR(msd[t], expected, 1e-9) << "lag t=" << t;
            EXPECT_DOUBLE_EQ(lag[t], dt * t);
        }
        EXPECT_DOUBLE_EQ(msd[0], 0.0);
    }

    auto acc = MSD{/*max_lag=*/1}.accumulator();
    const std::array<double, 9> cell = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    acc.push({0, 0, 0}, /*dt=*/0.5, cell);
    acc.push({1, 0, 0}, /*dt=*/0.5, cell);
    EXPECT_EQ(acc.n_frames(), 2);
    const auto curve = acc.finish();
    const auto msd = curve.values();
    ASSERT_EQ(msd.size(), 2u);
    EXPECT_DOUBLE_EQ(msd[0], 0.0);
    EXPECT_NEAR(msd[1], 1.0, 1e-12);
    EXPECT_EQ(curve.lag_times(), (std::vector<double>{0.0, 0.5}));
}

TEST(MSD, ConstructorRejectsOutOfRangeLagOrStride)
{
    EXPECT_THROW(MSD{0}, std::invalid_argument);
    EXPECT_THROW((MSD{2, MsdOrigins::All, 0}), std::invalid_argument);
    EXPECT_THROW((MSD{2, MsdOrigins::First, 2}), std::invalid_argument);
}

// ── VACF ─────────────────────────────────────────────────────────────

// molpy Vacf defaults (module doc table + `Correlator` docs): each DOF
// mean-subtracted, unbiased 1/(T - t) origin average, mean over DOF.
TEST(VACF, AccumulatorComputesUnbiasedMeanSubtractedAutocorrelation)
{
    // One velocity frame of n_dof = 3:
    //   dof 0 alternates +1/-1 (mean 0)  -> fluctuation ±1
    //   dof 1 alternates  2/ 0 (mean 1)  -> fluctuation ±1
    //   dof 2 stays zero                 -> contributes 0
    // so C(k) = (1 + 1 + 0)/3 · (-1)^k = (2/3)(-1)^k at every lag.
    {
        const int n_frames = 8;
        const int max_lag = 4;
        auto acc = VACF{max_lag}.accumulator();
        for (int t = 0; t < n_frames; ++t)
        {
            acc.push({(t % 2 == 0) ? 1.0 : -1.0, (t % 2 == 0) ? 2.0 : 0.0, 0.0},
                     /*dt=*/1.0);
        }
        EXPECT_EQ(acc.n_frames(), n_frames);
        const auto curve = acc.finish();
        const std::vector<double> vacf = curve.values();
        ASSERT_EQ(vacf.size(), static_cast<std::size_t>(max_lag + 1));
        for (int k = 0; k <= max_lag; ++k)
        {
            EXPECT_NEAR(vacf[k], (2.0 / 3.0) * ((k % 2 == 0) ? 1.0 : -1.0), 1e-12) << "lag " << k;
            EXPECT_DOUBLE_EQ(curve.lag_times()[k], static_cast<double>(k));
        }
    }
    // molpy `compute::time_series` module doc example: two DOF over four
    // frames, v = (1,0) (0,1) (-1,0) (0,-1) — each DOF has zero mean, so the
    // unbiased C(0) = <v_d²> = 0.5, C(1) = 0, C(2) = -0.5.
    {
        const std::vector<double> vel = {1, 0, 0, 1, -1, 0, 0, -1};
        auto acc = VACF{/*max_lag=*/2}.accumulator();
        for (std::size_t t = 0; t < 4; ++t)
            acc.push({vel[2 * t], vel[2 * t + 1]}, /*dt=*/1.0);
        const auto acf = acc.finish().values();
        ASSERT_EQ(acf.size(), 3u);
        EXPECT_NEAR(acf[0], 0.5, 1e-12);
        EXPECT_NEAR(acf[1], 0.0, 1e-12);
        EXPECT_NEAR(acf[2], -0.5, 1e-12);
    }
}

TEST(VACF, ConstructorRejectsZeroMaxLag) { EXPECT_THROW(VACF{0}, std::invalid_argument); }

// ── CorrelatorAccumulator ────────────────────────────────────────────

// Fewer frames than max_lag + 1 (including a single frame or none) is a
// molpy refusal, never an empty or clamped curve ("max_lag ≤ T − 1 (a lag
// with no origin is OutOfRange, never clamped)"), for MSD and VACF alike.
TEST(CorrelatorAccumulator, FinishRejectsFewerThanMaxLagPlusOneFrames)
{
    EXPECT_THROW(ballistic_curve(MSD{1}, 1.0, 2.0, 1, 1.0), std::runtime_error);
    EXPECT_THROW(ballistic_curve(MSD{1}, 1.0, 2.0, 0, 1.0), std::runtime_error);
    EXPECT_THROW(ballistic_curve(MSD{5}, 1.0, 2.0, 4, 1.0), std::runtime_error);

    auto one = VACF{1}.accumulator();
    one.push({1.0, 2.0, 3.0}, 1.0); // 1 frame, 3 dof
    EXPECT_THROW((void)one.finish(), std::runtime_error);
    auto two = VACF{2}.accumulator();
    two.push({1.0, 2.0, 3.0}, 1.0);
    two.push({4.0, 5.0, 6.0}, 1.0); // 2 frames
    EXPECT_THROW((void)two.finish(), std::runtime_error);
    EXPECT_THROW((void)VACF{1}.accumulator().finish(), std::runtime_error);
}

TEST(CorrelatorAccumulator, PushRejectsRaggedPositionFrame)
{
    // 10 values do not split into blocked x|y|z.
    auto acc = MSD{1}.accumulator();
    EXPECT_THROW(acc.push(std::vector<double>(10, 0.0), 1.0), std::runtime_error);
    EXPECT_EQ(acc.n_frames(), 0);
}

// A step longer than half the cell height is a wrapped trajectory; the frame
// is refused and the state is unchanged.
TEST(CorrelatorAccumulator, PushRejectsWrappedStepAndKeepsState)
{
    auto acc = MSD{/*max_lag=*/1}.accumulator();
    const std::array<double, 9> cell = {4, 0, 0, 0, 4, 0, 0, 0, 4};
    acc.push({0.1, 0, 0}, 1.0, cell);
    EXPECT_THROW(acc.push({3.9, 0, 0}, 1.0, cell), std::runtime_error);
    EXPECT_EQ(acc.n_frames(), 1);
}

TEST(CorrelatorAccumulator, PushRejectsChangedWidthOrIntervalAndKeepsState)
{
    auto acc = VACF{1}.accumulator();
    acc.push({1.0, 2.0}, 1.0);
    EXPECT_THROW(acc.push({1.0, 2.0, 3.0}, 1.0), std::runtime_error);
    EXPECT_THROW(acc.push({1.0, 2.0}, 2.0), std::runtime_error);
    EXPECT_EQ(acc.n_frames(), 1);
}

// ── LinearFit ────────────────────────────────────────────────────────

// Einstein composition: for MSD(τ) = c·i² at lags τ = i·dt, i = s..e
// consecutive, the least-squares slope of i² on i is (s + e), so
// slope = c·(s + e)/dt — an exact check that the curve, its lag times and
// the fit window reach molpy unchanged. The full window [0, 1] over one atom
// at unit speed (MSD(t) = t² over lags 0..9) gives slope 9, intercept -12.
TEST(LinearFit, ComputeFitsLineOverRequestedWindow)
{
    {
        const double a = 1.0;
        const double b = 2.0;
        const double dt = 2.0;
        const int n_frames = 11;
        const int max_lag = 10;
        const double c = (a * a + b * b) / 2.0;
        const auto fit = LinearFit{0.2, 0.8}.compute(ballistic_curve(MSD{max_lag}, a, b, n_frames, dt));
        EXPECT_EQ(fit.fit_start, 2);
        EXPECT_EQ(fit.fit_end, 8);
        EXPECT_NEAR(fit.slope, c * (2 + 8) / dt, 1e-9);
        EXPECT_NEAR(fit.slope / (2.0 * 3), c * 10.0 / dt / 6.0, 1e-9);
    }
    {
        auto acc = MSD{9}.accumulator();
        for (int t = 0; t < 10; ++t)
            acc.push({static_cast<double>(t), 0, 0}, 1.0);
        const auto fit = LinearFit{0.0, 1.0}.compute(acc.finish());
        EXPECT_NEAR(fit.slope, 9.0, 1e-9);
        EXPECT_NEAR(fit.intercept, -12.0, 1e-9);
        EXPECT_EQ(fit.fit_start, 0);
        EXPECT_EQ(fit.fit_end, 9);
    }
}

TEST(LinearFit, ConstructorRejectsReversedWindow) { EXPECT_THROW((LinearFit{0.8, 0.2}), std::invalid_argument); }

// ── RDF / RDFAccumulator ─────────────────────────────────────────────

TEST(RDF, ConstructorRejectsOutOfRangeBinsOrRange)
{
    EXPECT_THROW((RDF{0, 4.0, 0.0}), std::invalid_argument);
    EXPECT_THROW((RDF{10, 1.0, 2.0}), std::invalid_argument);
}

TEST(RDFAccumulator, FinishNormalizesOnePairInOneBin)
{
    // Two particles 1.5 Å apart in a 20 Å cube (blocked x|y|z: (0,0,0) and
    // (0,1.5,0)): the one pair lands in bin [1, 2), whose ideal-gas shell
    // volume 4π/3·(2³ − 1³) gives g = 2·1 / (ρ·V_shell·N) = 4000 / V_shell
    // with ρ = 2 / 8000 Å⁻³ and N = 2.
    auto acc = RDF(/*n_bins=*/5, /*r_max=*/5.0, /*r_min=*/0.0).accumulator();
    const std::array<double, 9> cell = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    acc.push({0, 0, 0, 1.5, 0, 0}, cell);
    const auto g = acc.finish();
    ASSERT_EQ(g.rdf.size(), 5u);
    ASSERT_EQ(g.bin_centers.size(), 5u);
    ASSERT_EQ(g.bin_edges.size(), 6u);
    EXPECT_EQ(g.n_frames, 1);
    EXPECT_DOUBLE_EQ(g.volume, 8000.0);
    const double v_shell = 4.0 / 3.0 * M_PI * (8.0 - 1.0);
    for (std::size_t i = 0; i < 5; ++i)
    {
        EXPECT_NEAR(g.bin_centers[i], static_cast<double>(i) + 0.5, 1e-12);
        EXPECT_DOUBLE_EQ(g.n_r[i], i == 1 ? 1.0 : 0.0) << "bin " << i;
        EXPECT_NEAR(g.rdf[i], i == 1 ? 4000.0 / v_shell : 0.0, 1e-9) << "bin " << i;
    }
}

TEST(RDFAccumulator, FinishRejectsEmptyAccumulator)
{
    auto acc = RDF(/*n_bins=*/4, /*r_max=*/4.0, /*r_min=*/0.0).accumulator();
    EXPECT_THROW((void)acc.finish(), std::runtime_error); // no frame yet
    const std::array<double, 9> cell = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    acc.push({0, 1.0, 0, 0, 0, 0}, cell);
    EXPECT_EQ(acc.n_frames(), 1);
    EXPECT_EQ(acc.finish().rdf.size(), 4u);
}

TEST(RDFAccumulator, PushRejectsSingularCellAndKeepsState)
{
    auto acc = RDF(/*n_bins=*/4, /*r_max=*/4.0, /*r_min=*/0.0).accumulator();
    const std::array<double, 9> cell = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    acc.push({0, 1.0, 0, 0, 0, 0}, cell);
    const std::array<double, 9> singular{};
    EXPECT_THROW(acc.push({0, 1.0, 0, 0, 0, 0}, singular), std::runtime_error);
    EXPECT_EQ(acc.n_frames(), 1);
}
