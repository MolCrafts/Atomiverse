/// @file tests/cpu/semiempirical/test_scc_method.cpp
/// @brief Unit tests of `cpu::semiempirical::SccDriver`
///        (cpu/semiempirical/scc_method.h): the stage order, accept-versus-mix
///        rule, budget and tolerance validation of `solve()`.

#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/scc_method.h"

using ATV::cpu::semiempirical::SccDriver;
using ATV::cpu::semiempirical::SccOutcome;

TEST(SccDriver, SolveRunsShiftDiagonalizeChargesThenAccept) {
    std::string order;
    SccDriver scc;
    const SccOutcome out = scc.solve(
        nullptr, /*max_iter=*/1, /*tol=*/1e-8, [&] { order += "S"; },
        [&] { order += "D"; },
        [&] {
            order += "C";
            scc.set_residual(1e-12);
        },
        [&] { order += "A"; }, [&] { order += "M"; });
    EXPECT_EQ(order, "SDCA");
    EXPECT_EQ(out.iterations, 1);
    EXPECT_DOUBLE_EQ(out.residual, 1e-12);
    EXPECT_TRUE(out.converged);
}

TEST(SccDriver, SolveMixesUntilResidualDropsBelowTolThenAcceptsOnce) {
    const double script[] = {0.5, 0.05, 1e-9};
    int step = 0;
    int accepts = 0;
    int mixes = 0;
    SccDriver scc;
    const SccOutcome out = scc.solve(
        nullptr, /*max_iter=*/3, /*tol=*/1e-8, [] {}, [] {},
        [&] { scc.set_residual(script[step++]); }, [&] { ++accepts; },
        [&] { ++mixes; });
    EXPECT_EQ(out.iterations, 3);
    EXPECT_TRUE(out.converged);
    EXPECT_DOUBLE_EQ(out.residual, 1e-9);
    EXPECT_EQ(mixes, 2);
    EXPECT_EQ(accepts, 1);
}

TEST(SccDriver, SolveStaysUnconvergedWhenResidualStaysAboveTol) {
    int accepts = 0;
    int mixes = 0;
    SccDriver scc;
    const SccOutcome out = scc.solve(
        nullptr, /*max_iter=*/3, /*tol=*/1e-8, [] {}, [] {},
        [&] { scc.set_residual(1.0); }, [&] { ++accepts; }, [&] { ++mixes; });
    EXPECT_EQ(out.iterations, 3);
    EXPECT_FALSE(out.converged);
    EXPECT_DOUBLE_EQ(out.residual, 1.0);
    EXPECT_EQ(mixes, 3);
    EXPECT_EQ(accepts, 0);
}

TEST(SccDriver, SolveDoesNotAcceptResidualEqualToTol) {
    int accepts = 0;
    int mixes = 0;
    SccDriver scc;
    const SccOutcome out = scc.solve(
        nullptr, /*max_iter=*/1, /*tol=*/1e-8, [] {}, [] {},
        [&] { scc.set_residual(1e-8); }, [&] { ++accepts; }, [&] { ++mixes; });
    EXPECT_EQ(out.iterations, 1);
    EXPECT_FALSE(out.converged);
    EXPECT_EQ(mixes, 1);
    EXPECT_EQ(accepts, 0);
}

TEST(SccDriver, SolveWithZeroBudgetRunsNoStage) {
    int calls = 0;
    SccDriver scc;
    const SccOutcome out = scc.solve(
        nullptr, /*max_iter=*/0, /*tol=*/1e-8, [&] { ++calls; },
        [&] { ++calls; }, [&] { ++calls; }, [&] { ++calls; }, [&] { ++calls; });
    EXPECT_EQ(out.iterations, 0);
    EXPECT_DOUBLE_EQ(out.residual, 0.0);
    EXPECT_FALSE(out.converged);
    EXPECT_EQ(calls, 0);
}

TEST(SccDriver, SolveRejectsNegativeBudget) {
    SccDriver scc;
    EXPECT_THROW(scc.solve(
                     nullptr, -1, 1e-8, [] {}, [] {}, [] {}, [] {}, [] {}),
                 std::invalid_argument);
}

TEST(SccDriver, SolveRejectsInvalidResidualAndCanRetry) {
    SccDriver scc;
    int accepts = 0, mixes = 0;
    for (double residual : {std::numeric_limits<double>::quiet_NaN(),
                            std::numeric_limits<double>::infinity(), -1.0}) {
        EXPECT_THROW(scc.solve(
                         nullptr, 1, 1e-8, [] {}, [] {},
                         [&] { scc.set_residual(residual); },
                         [&] { ++accepts; }, [&] { ++mixes; }),
                     std::runtime_error);
    }
    EXPECT_THROW(scc.solve(
                     nullptr, 1, 1e-8, [] {}, [] {}, [] {}, [&] { ++accepts; },
                     [&] { ++mixes; }),
                 std::runtime_error);
    EXPECT_EQ(accepts, 0);
    EXPECT_EQ(mixes, 0);
    const auto out = scc.solve(
        nullptr, 1, 1e-8, [] {}, [] {}, [&] { scc.set_residual(0.0); },
        [&] { ++accepts; }, [&] { ++mixes; });
    EXPECT_TRUE(out.converged);
    EXPECT_EQ(accepts, 1);
    EXPECT_EQ(mixes, 0);
}

TEST(SccDriver, SolveWithZeroBudgetDoesNotReuseConvergedStatus) {
    SccDriver scc;
    EXPECT_TRUE(scc.solve(
                       nullptr, 1, 1e-8, [] {}, [] {},
                       [&] { scc.set_residual(0.0); }, [] {}, [] {})
                    .converged);
    const auto out =
        scc.solve(nullptr, 0, 1e-8, [] {}, [] {}, [] {}, [] {}, [] {});
    EXPECT_FALSE(out.converged);
    EXPECT_EQ(out.iterations, 0);
}

TEST(SccDriver, SolveRejectsInvalidToleranceBeforeStages) {
    SccDriver scc;
    int calls = 0;
    for (double tol : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(
            scc.solve(
                nullptr, 1, tol, [&] { ++calls; }, [] {}, [] {}, [] {}, [] {}),
            std::invalid_argument);
    EXPECT_EQ(calls, 0);
}
