/// @file tests/cpu/semiempirical/test_nddo_solver_methods.cpp
/// @brief Spin support and atomic reference conventions are independent.
#include "../../../src/cpu/semiempirical/nddo_solver_methods.h"

#include <gtest/gtest.h>

namespace
{
using ATV::cpu::semiempirical::internal::nddo_solver_rules;
using ATV::cpu::semiempirical::internal::NddoShell;
using Method = ATV::semiempirical::SemiEmpiricalMethod;

TEST(NddoSolverMethods, NddoSolverRulesKeepSpinSupportIndependentOfCharge)
{
    for (int charge : {-1, 0, 1})
    {
        const auto doublet = nddo_solver_rules(Method::AM1, charge, 2);
        EXPECT_EQ(doublet.shell, NddoShell::unrestricted);
        EXPECT_EQ(doublet.state_error, nullptr);
        for (Method method : {Method::RM1, Method::MNDO, Method::PM3})
            EXPECT_EQ(nddo_solver_rules(method, charge).shell, NddoShell::restricted);
        EXPECT_EQ(nddo_solver_rules(static_cast<Method>(-1), charge).shell, NddoShell::unsupported);
    }
}

TEST(NddoSolverMethods, NddoSolverRulesSelectRoundedReferencesOnlyForMndoAndPm3Ions)
{
    for (Method method : {Method::AM1, Method::RM1, Method::MNDO, Method::PM3})
    {
        for (int charge : {-1, 0, 1})
        {
            SCOPED_TRACE(testing::Message() << ATV::semiempirical::nddo_method_name(method) << " charge " << charge);
            const auto rules = nddo_solver_rules(method, charge);
            const bool ionic_reference = charge != 0 && (method == Method::MNDO || method == Method::PM3);
            EXPECT_EQ(rules.state_error, nullptr);
            EXPECT_EQ(rules.sto6g, ionic_reference);
            EXPECT_EQ(rules.rounded_atomic_heat, ionic_reference);
        }
    }
}

} // namespace
