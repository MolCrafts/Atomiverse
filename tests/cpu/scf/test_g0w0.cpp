#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/g0w0.h"
#include "atomiverse/cpu/scf/rhf.h"

namespace
{
using namespace ATV::cpu::scf;

TEST(G0W0, RunRejectsMissingReference)
{
    const RHF rhf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(G0W0<RHF>{rhf}.run()), std::runtime_error);
}
} // namespace
