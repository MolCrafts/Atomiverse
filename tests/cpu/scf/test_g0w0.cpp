#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/g0w0.h"
#include "atomiverse/cpu/scf/rhf.h"

namespace
{
using namespace ATV::cpu::scf;

TEST(G0W0, ConstructorDefaultsToNonlinear)
{
    const RHF rhf{BasisSet::STO3G};
    EXPECT_FALSE(G0W0<RHF>{rhf}.linearized());
    EXPECT_TRUE((G0W0<RHF>{rhf, true}.linearized()));
}

TEST(G0W0, RunRejectsMissingReference)
{
    const RHF rhf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(G0W0<RHF>{rhf}.run()), std::runtime_error);
    const G0W0<RHF> linearized{rhf, true};
    EXPECT_THROW(static_cast<void>(linearized.run()), std::runtime_error);
}
} // namespace
