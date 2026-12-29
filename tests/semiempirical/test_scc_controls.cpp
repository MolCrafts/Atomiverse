/// @file tests/semiempirical/test_scc_controls.cpp
/// @brief Unit tests of `SccControls` (semiempirical/scc_controls.h).

#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/semiempirical/scc_controls.h"

namespace
{

/// A method that refuses changes once `compiled`.
struct Method final : ATV::semiempirical::SccControls
{
    Method() : SccControls("Method", 50, 0.4) {}
    bool compiled = false;

  private:
    void require_changeable_() const override
    {
        if (compiled)
            throw std::logic_error("compiled");
    }
};

} // namespace

TEST(SccControls, ConstructorTakesMethodDefaults)
{
    const Method m;
    EXPECT_EQ(m.tol(), 1e-8);
    EXPECT_EQ(m.max_iter(), 50);
    EXPECT_EQ(m.mix_beta(), 0.4);
}

TEST(SccControls, SetConvergenceRejectsInvalidValueAndNamesMethod)
{
    Method m;
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(m.set_convergence(bad), std::invalid_argument);
    EXPECT_EQ(m.tol(), 1e-8);
    try
    {
        m.set_convergence(0);
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find("Method"), std::string::npos);
    }
}

TEST(SccControls, SetMaxIterRejectsZero)
{
    Method m;
    EXPECT_THROW(m.set_max_iter(0), std::invalid_argument);
    m.set_max_iter(1);
    EXPECT_EQ(m.max_iter(), 1);
}

TEST(SccControls, SetMixingAcceptsOnlyHalfOpenUnitInterval)
{
    Method m;
    for (double bad : {0., -0.1, 1.1, std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(m.set_mixing(bad), std::invalid_argument);
    m.set_mixing(1);
    EXPECT_EQ(m.mix_beta(), 1);
}

TEST(SccControls, SettersRefuseChangeOfCompiledLoop)
{
    Method m;
    m.compiled = true;
    EXPECT_THROW(m.set_convergence(1e-9), std::logic_error);
    EXPECT_THROW(m.set_max_iter(9), std::logic_error);
    EXPECT_THROW(m.set_mixing(0.1), std::logic_error);
    EXPECT_EQ(m.tol(), 1e-8);
    EXPECT_EQ(m.max_iter(), 50);
    EXPECT_EQ(m.mix_beta(), 0.4);
}
