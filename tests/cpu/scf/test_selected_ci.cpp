#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/selected_ci.h"
#include <gtest/gtest.h>

TEST(SelectedCI, RunRejectsPeriodicReference) {
    using namespace ATV::cpu::scf;
    RHF hf{BasisSet::STO3G};
    hf.periodic = true;
    ATV::cpu::Frame frame;
    EXPECT_THROW(SelectedCI{hf}.run(frame), std::invalid_argument);
}
