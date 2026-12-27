#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rpa.h"
#include <gtest/gtest.h>

TEST(DirectRPA, RunRequiresConvergedReference) {
    using namespace ATV::cpu::scf;
    RHF hf;
    EXPECT_THROW(DirectRPA<RHF>{hf}.run(), std::runtime_error);
}
