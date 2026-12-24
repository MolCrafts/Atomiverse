/// @file tests/cpu/component/test_context.cpp
/// @brief Unit tests of cpu/component/context.h: a default-constructed
///        `cpu::Context` has today's flat core defaults and every service
///        slice unset ("field unset = service unavailable").

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/context.h"

using namespace ATV;

TEST(Context, ConstructorSetsCoreDefaults) {
    cpu::Context ctx;
    EXPECT_EQ(ctx.n_threads, 0);
    EXPECT_EQ(ctx.mpi_rank, 0);
    EXPECT_EQ(ctx.mpi_size, 1);
    EXPECT_EQ(ctx.profile, nullptr);
}

/// The Context borrows the active loop's status; a bare Context is attached
/// to no loop at all (null until a Driver runs).
TEST(LoopServices, ConstructorLeavesStatusAndMetricsNull) {
    cpu::Context ctx;
    EXPECT_EQ(ctx.loop.status, nullptr);
    EXPECT_EQ(ctx.loop.metrics, nullptr);
}

TEST(DynamicsServices, ConstructorLeavesServicesUnset) {
    cpu::Context ctx;
    EXPECT_EQ(ctx.md.dd, nullptr);
    EXPECT_EQ(ctx.md.pair_list, nullptr);
    EXPECT_FALSE(ctx.md.is_last_step);
}

TEST(SamplingServices, ConstructorLeavesServicesUnset) {
    cpu::Context ctx;
    EXPECT_EQ(ctx.mc.proposal, nullptr);
    EXPECT_EQ(ctx.mc.rng, nullptr);
}

TEST(OptimizeServices, ConstructorLeavesServicesUnset) {
    cpu::Context ctx;
    EXPECT_EQ(ctx.opt.reeval_forces, nullptr); // std::function null-comparison
    EXPECT_FALSE(static_cast<bool>(ctx.opt.reeval_forces));
    EXPECT_FALSE(ctx.opt.line_search_trial);
}

TEST(CaptureServices, ConstructorLeavesBufferUnset) {
    cpu::Context ctx;
    EXPECT_EQ(ctx.capture.buffer, nullptr);
}
