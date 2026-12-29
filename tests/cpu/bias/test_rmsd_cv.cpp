#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/bias/rmsd_cv.h"

using namespace ATV;
using cpu::bias::RmsdCV;

TEST(RmsdCV, ConstructorRejectsInvalidReference)
{
    EXPECT_THROW((RmsdCV{cpu::Frame{}}), std::invalid_argument);
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = f.span(kAtom_tag)[1] = 8;
    EXPECT_THROW((RmsdCV{f}), std::invalid_argument);
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_z)[1] = NAN;
    EXPECT_THROW((RmsdCV{f}), std::invalid_argument);
}

TEST(RmsdCV, BuildRequiresUniqueLocalMatches)
{
    cpu::Frame ref(1);
    cpu::Frame f(2);
    ref.span(kAtom_tag)[0] = 7;
    RmsdCV cv(ref);
    f.span(kAtom_tag)[0] = 2;
    f.span(kAtom_tag)[1] = 3;
    EXPECT_THROW(cv.build(f), std::invalid_argument);
    f.span(kAtom_tag)[0] = 7;
    cv.build(f);
    cv.build(f);
    f.span(kAtom_tag)[0] = f.span(kAtom_tag)[1] = 7;
    EXPECT_THROW(cv.build(f), std::invalid_argument);
    f.span(kAtom_tag)[1] = 3;
    EXPECT_NO_THROW(cv.build(f));
    EXPECT_DOUBLE_EQ(cv.evaluate(f, nullptr), 0.);
}

TEST(RmsdCV, EvaluateTracksReorderedSubsetAndZeroThreshold)
{
    cpu::Frame f(3);
    f.span(kAtom_tag)[0] = 77;
    f.span(kAtom_tag)[1] = 12;
    f.span(kAtom_tag)[2] = 5;
    auto x = f.span(kAtom_x);
    x[1] = 2;
    cpu::Frame ref(f);
    ref.set_nlocal(2);
    RmsdCV cv(ref);
    ref.span(kAtom_x)[1] = 17;
    cv.build(f);
    double g[9];
    for (double delta : {0., 5e-10, 2e-9})
    {
        x[1] = 2 + 2 * delta;
        const double r = cv.evaluate(f, g);
        if (delta < 1e-9)
        {
            EXPECT_EQ(r, 0);
            for (double d : g)
                EXPECT_EQ(d, 0);
        }
        else
        {
            EXPECT_NEAR(r, delta, 1e-15);
        }
    }
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[2]);
    x[2] = -2;
    x[1] = 2;
    f.clear_tag_index();
    std::fill_n(g, 9, 100.);
    EXPECT_DOUBLE_EQ(cv.evaluate(f, g), 1.);
    EXPECT_DOUBLE_EQ(g[3], 0.5);
    EXPECT_DOUBLE_EQ(g[6], -0.5);
    for (int j = 0; j < 3; ++j)
        EXPECT_EQ(g[j], 0);
}

TEST(RmsdCV, EvaluateDifferentiatesProperFitWithoutNetForceOrTorque)
{
    cpu::Frame f(4);
    for (int i = 0; i < 4; ++i)
        f.span(kAtom_tag)[i] = 10 * i + 1;
    auto x = f.span(kAtom_x);
    auto y = f.span(kAtom_y);
    auto z = f.span(kAtom_z);
    x[1] = 1;
    y[2] = 2;
    z[3] = 3;
    RmsdCV cv(f);
    cv.build(f);
    x[1] = -1;
    double g[12];
    const double r = cv.evaluate(f, g);
    EXPECT_GT(r, 0);
    EXPECT_DOUBLE_EQ(r, cv.evaluate(f, nullptr));
    double force[3]{};
    double torque[3]{};
    constexpr double h = 1e-5;
    for (int i = 0; i < 4; ++i)
    {
        double p[] = {x[i], y[i], z[i]};
        int j = 0;
        for (auto col : {x, y, z})
        {
            const int a = (j + 1) % 3;
            const int b = (j + 2) % 3;
            force[j] += g[3 * i + j];
            torque[j] += p[a] * g[3 * i + b] - p[b] * g[3 * i + a];
            col[i] = p[j] + h;
            const double plus = cv.evaluate(f, nullptr);
            col[i] = p[j] - h;
            const double minus = cv.evaluate(f, nullptr);
            col[i] = p[j];
            EXPECT_NEAR(g[3 * i + j], (plus - minus) / (2 * h), 1e-9);
            ++j;
        }
    }
    for (double d : force)
        EXPECT_NEAR(d, 0, 1e-14);
    for (double d : torque)
        EXPECT_NEAR(d, 0, 1e-14);
}

TEST(RmsdCV, EvaluateRejectsUnbuiltAndNonfiniteInputs)
{
    cpu::Frame f(1);
    RmsdCV cv(f);
    EXPECT_THROW(cv.evaluate(f, nullptr), std::logic_error);
    cv.build(f);
    f.span(kAtom_y)[0] = INFINITY;
    EXPECT_THROW(cv.evaluate(f, nullptr), std::runtime_error);
}

TEST(RmsdCV, EvaluateRemovesLargeRigidTranslation)
{
    cpu::Frame f(4);
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_x)[i] = 0.125 * i;
        f.span(kAtom_y)[i] = i * i;
        f.span(kAtom_z)[i] = i == 1 ? 2 : 0;
    }
    RmsdCV cv(f);
    cv.build(f);
    for (int i = 0; i < 4; ++i)
        f.span(kAtom_x)[i] += 1e15;
    EXPECT_EQ(cv.evaluate(f, nullptr), 0);
}

TEST(RmsdCV, EvaluateRevalidatesOwnedSelectionAfterGrowthAndRecovery)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 7;
    f.span(kAtom_tag)[1] = 4;
    RmsdCV cv(f);
    cv.build(f);
    f.grow(f.capacity() + 1);
    f.set_nlocal(1);
    f.set_nghost(1);
    EXPECT_THROW(cv.evaluate(f, nullptr), std::invalid_argument);
    f.set_nghost(0);
    f.set_nlocal(2);
    f.span(kAtom_x)[1] = 2;
    f.set_nghost(1);
    f.span(kAtom_tag)[2] = 7;
    EXPECT_DOUBLE_EQ(cv.evaluate(f, nullptr), 1);
    f.set_nghost(0);
    f.set_nlocal(3);
    EXPECT_THROW(cv.evaluate(f, nullptr), std::invalid_argument);
}
