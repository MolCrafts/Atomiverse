#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/selected_ci.h"
#include <climits>
#include <gtest/gtest.h>

TEST(SelectedCI, RunRejectsInvalidInputsBeforeRHF) {
    using namespace ATV::cpu::scf;
    RHF hf{BasisSet::STO3G};
    ATV::cpu::Frame frame;
    SelectedCI method{hf};
    method.max_cycle = INT_MAX / 57 + 1;
    try {
        method.calc_energy(frame);
        FAIL() << "Expected unsafe action count to be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(),
                     "SelectedCI: invalid thresholds or workspace bounds");
    }
    hf.periodic = true;
    EXPECT_THROW(SelectedCI{hf}.calc_energy(frame), std::invalid_argument);
}
