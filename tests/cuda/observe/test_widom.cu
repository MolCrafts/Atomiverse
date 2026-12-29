#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/observe/widom.h"

namespace
{
using ATV::cpu::WidomPotential;
using ATV::cuda::Widom;

TEST(Widom, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW(Widom(1., 1., 1., 0.), std::invalid_argument);
    EXPECT_THROW(Widom(1., 2., 1, 1, WidomPotential::lj_cut), std::invalid_argument);
}

TEST(Widom, SampleCountsEmptyAndExcludedTrialsAcrossFrames)
{
    ATV::cpu::Frame host(1);
    ATV::cpu::Frame empty(0);
    host.box = empty.box = ATV::cpu::Box::cubic(8.);
    host.span(ATV::kAtom_x)[0] = host.span(ATV::kAtom_y)[0] = host.span(ATV::kAtom_z)[0] = 0.;
    Widom w(1., 8., 257, 1, WidomPotential::hard_sphere);
    w.sample(host);
    EXPECT_TRUE(std::isnan(w.mu_ex()));
    EXPECT_EQ(w.boltzmann_avg(), 0.);
    w.sample(empty);
    EXPECT_EQ(w.n_insertions(), 514);
    EXPECT_EQ(w.boltzmann_avg(), 0.5);
    EXPECT_DOUBLE_EQ(w.mu_ex(), std::log(2.));
}

TEST(Widom, SampleVisitsEachPeriodicBinOnceAndUsesStrictBoundaries)
{
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::cubic(8.);
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> u(0., 8.);
    const double x = u(rng);
    const double y = u(rng);
    const double z = u(rng);
    auto a = f.span(ATV::kAtom_x);
    auto b = f.span(ATV::kAtom_y);
    auto c = f.span(ATV::kAtom_z);
    a[0] = x + 2;
    b[0] = y;
    c[0] = z;
    a[1] = x;
    b[1] = y + 4;
    c[1] = z;
    Widom hs(1., 2., 1, 1, WidomPotential::hard_sphere);
    hs.sample(f);
    EXPECT_EQ(hs.boltzmann_avg(), 1.);
    Widom lj(1., 1., 1., 2., 1);
    lj.sample(f);
    EXPECT_EQ(lj.mu_ex(), 0.);
    a[0] = x + 16 + 1.125;
    for (double cutoff : {3., 5.})
    {
        Widom trial(0.001, 1., 1., cutoff, 1);
        ATV::cpu::Widom ref(0.001, 1., 1., cutoff, 1);
        trial.sample(f);
        ref.sample(f);
        EXPECT_NEAR(trial.mu_ex(), ref.mu_ex(), 1e-14);
        EXPECT_TRUE(std::isinf(trial.boltzmann_avg()));
    }
    for (double wrap : {0., 8.})
    {
        a[0] = x + 8.5;
        b[0] = y + wrap;
        c[0] = z - wrap;
        hs.reset();
        hs.sample(f);
        EXPECT_TRUE(std::isnan(hs.mu_ex()));
        lj.reset();
        lj.sample(f);
        EXPECT_EQ(lj.boltzmann_avg(), 0.);
        EXPECT_TRUE(std::isfinite(lj.mu_ex()));
    }
}

TEST(Widom, SampleMatchesDenseCpuAcrossBufferReuseAndTail)
{
    ATV::cpu::Frame host(64);
    host.box = ATV::cpu::Box::cubic(5.);
    for (int i = 0; i < 64; ++i)
    {
        host.span(ATV::kAtom_x)[i] = 1.25 * (i % 4);
        host.span(ATV::kAtom_y)[i] = 1.25 * (i / 4 % 4);
        const int layer = i / 16;
        host.span(ATV::kAtom_z)[i] = 1.25 * layer;
    }
    constexpr int trials = 32781;
    Widom gpu(3., 1., 1., 2.5, trials, 42);
    ATV::cpu::Widom cpu(3., 1., 1., 2.5, trials, 42);
    gpu.sample(host);
    cpu.sample(host);
    EXPECT_EQ(gpu.n_insertions(), trials);
    EXPECT_NEAR(gpu.boltzmann_avg(), cpu.boltzmann_avg(), 1e-9 * cpu.boltzmann_avg());
    EXPECT_NEAR(gpu.mu_ex(), cpu.mu_ex(), 1e-9 * std::abs(cpu.mu_ex()));
}

TEST(Widom, ResetRestartsSequenceAfterMultipleBatches)
{
    ATV::cpu::Frame f(1);
    f.box = ATV::cpu::Box::cubic(8.);
    f.span(ATV::kAtom_x)[0] = f.span(ATV::kAtom_y)[0] = f.span(ATV::kAtom_z)[0] = 0.;
    Widom w(1., 1., 1., 2.5);
    ATV::cpu::Widom cpu(1., 1., 1., 2.5);
    for (int i = 0; i < 2; ++i)
    {
        w.sample(f);
        cpu.sample(f);
        EXPECT_NEAR(w.boltzmann_avg(), cpu.boltzmann_avg(), 1e-9 * cpu.boltzmann_avg());
        EXPECT_NEAR(w.mu_ex(), cpu.mu_ex(), 1e-9 * std::abs(cpu.mu_ex()));
    }
    w.reset();
    EXPECT_EQ(w.n_insertions(), 0);
    EXPECT_TRUE(std::isnan(w.mu_ex()));
    cpu.reset();
    cpu.sample(f);
    w.sample(f);
    EXPECT_NEAR(w.mu_ex(), cpu.mu_ex(), 1e-9 * std::abs(cpu.mu_ex()));
}
} // namespace
