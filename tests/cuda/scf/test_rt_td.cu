#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/rt_td.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV::cuda::scf;
TEST(RTTDHF, RunRejectsOpenShellBeforeSCF) {
    RHF hf;
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 1;
    RTTDHF rt(hf, .01, 1, {});
    EXPECT_THROW(rt.run(frame), std::invalid_argument);
}
} // namespace
