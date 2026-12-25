#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rt_td.h"
#include <gtest/gtest.h>
#include <limits>
namespace {
using namespace ATV::cpu::scf;
TEST(RTTDHF, ConstructorRejectsInvalidControls) {
    RHF hf(BasisSet::STO3G);
    EXPECT_THROW(RTTDHF(hf, 0, 2, {}), std::invalid_argument);
    EXPECT_THROW(RTTDHF(hf, .1, -1, {}), std::invalid_argument);
    EXPECT_THROW(RTTDHF(hf, .1, 2, {}, false, 0), std::invalid_argument);
    EXPECT_THROW(
        RTTDHF(hf, .1, 2, {0, 0, std::numeric_limits<double>::infinity()}),
        std::invalid_argument);
}
TEST(RTTDHF, RunRejectsPeriodicReferenceBeforeSCF) {
    RHF hf(BasisSet::STO3G);
    hf.periodic = true;
    ATV::cpu::Frame frame(2);
    RTTDHF method(hf, .01, 1, {});
    EXPECT_THROW(method.run(frame), std::invalid_argument);
}
} // namespace
