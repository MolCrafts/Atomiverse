#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rt_td.h"
#include "atomiverse/cpu/scf/uhf.h"
#include <gtest/gtest.h>
#include <limits>
namespace
{
using namespace ATV::cpu::scf;
// Density storage for 0−, 0+, then steps 1 through 5.
using ATV::scf::internal::RTSnapshots;
constexpr RTSnapshots every{5, 1}, last{5, 6}, uneven{5, 2};
static_assert(every.size() == 7 && every.slot(0) == 0 && every.slot(1) == 1 && every.slot(6) == 6);
static_assert(last.size() == 3 && last.slot(1) == 1 && last.slot(5) == -1 && last.slot(6) == 2);
static_assert(uneven.size() == 5 && uneven.slot(2) == -1 && uneven.slot(3) == 2 && uneven.slot(4) == -1 &&
              uneven.slot(5) == 3 && uneven.slot(6) == 4);

TEST(RTTDHF, ConstructorRejectsInvalidControls)
{
    RHF hf(BasisSet::STO3G);
    EXPECT_THROW(RTTDHF(hf, 0, 2, {}), std::invalid_argument);
    EXPECT_THROW(RTTDHF(hf, .1, -1, {}), std::invalid_argument);
    EXPECT_THROW(RTTDHF(hf, .1, 2, {}, false, 0), std::invalid_argument);
    EXPECT_THROW(RTTDHF(hf, .1, 2, {0, 0, std::numeric_limits<double>::infinity()}), std::invalid_argument);
}
TEST(RTTDHF, RunRejectsPeriodicReferenceBeforeSCF)
{
    RHF hf(BasisSet::STO3G);
    hf.set_periodic(true);
    ATV::cpu::Frame frame(2);
    RTTDHF method(hf, .01, 1, {});
    EXPECT_THROW(method.run(frame), std::invalid_argument);
}

TEST(RTTDHF, RunRejectsShiftedUnrestrictedReferenceBeforeSCF)
{
    UHF hf(BasisSet::STO3G, 1, 0);
    hf.set_level_shift(.1);
    ATV::cpu::Frame frame(1);
    RTTDHF method(hf, .01, 1, {});
    EXPECT_THROW(method.run(frame), std::invalid_argument);
}
} // namespace
