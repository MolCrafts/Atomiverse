#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/gf2.h"
#include "atomiverse/cpu/scf/rhf.h"

namespace
{
using namespace ATV::cpu::scf;

TEST(GF2, RunRejectsMissingReference)
{
    const RHF rhf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(GF2<RHF>{rhf}.run()), std::runtime_error);
}
} // namespace
