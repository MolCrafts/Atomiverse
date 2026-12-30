/// @file tests/cpu/scf/test_ecp_potential.cpp
/// @brief Unit tests of `cpu::scf::EcpPotential` (cpu/scf/ecp_potential.h):
///        the (element, family) lookup constructor and its refusals.
///
/// The def2-ECP table structure is tested in basis_data/, the U-matrix
/// elements in internal/test_ecp_integrals.cpp, the IntegralWorkspace
/// valence wiring in internal/test_integrals.cpp and the ECP <-> x2c gate of
/// `calc_energy()` in test_mean_field_method.cpp.

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "atomiverse/cpu/scf/ecp_potential.h"

using namespace ATV;
using cpu::scf::EcpPotential;

TEST(EcpPotential, ConstructorLooksUpDef2EcpEntryOfAu)
{
    const EcpPotential au{molrs::Element::Au, "def2-ECP"};
    EXPECT_EQ(au.n_core, 60);
    ASSERT_EQ(au.channels.size(), 4u);
    EXPECT_EQ(au.channels.back().l, 3); // local U_L last
}

// All-electron element in the family: throws, names supported entries.
TEST(EcpPotential, ConstructorRejectsElementWithoutEcpNamingSupportedOnes)
{
    try
    {
        EcpPotential o{molrs::Element::O, "def2-ECP"};
        FAIL() << "expected std::runtime_error";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("def2-ECP"), std::string::npos) << msg;
        EXPECT_NE(msg.find("Supported"), std::string::npos) << msg;
        EXPECT_NE(msg.find("Au"), std::string::npos) << msg;
    }
}

// Unknown family name: throws, names the supported family.
TEST(EcpPotential, ConstructorRejectsUnknownFamilyNamingSupportedOne)
{
    try
    {
        EcpPotential i{molrs::Element::I, "stuttgart-rlc"};
        FAIL() << "expected std::runtime_error";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("def2-ECP"), std::string::npos) << e.what();
    }
}

// Basis Set Exchange Stuttgart RSC 1997 ECP. The last channel is local,
// distinct from the g projector even though its coefficient vanishes.
TEST(EcpPotential, ConstructorLooksUpSmallCoresOnlyInExtendedFamily)
{
    constexpr auto family = "def2-ECP+Stuttgart-RSC";
    const EcpPotential ce{molrs::Element::Ce, family};
    EXPECT_EQ(ce.n_core, 28);
    ASSERT_EQ(ce.channels.size(), 6U);
    ASSERT_EQ(ce.channels.front().terms.size(), 1U);
    EXPECT_DOUBLE_EQ(ce.channels.front().terms[0].coeff, 580.083457);
    const EcpPotential th{molrs::Element::Th, family};
    EXPECT_EQ(th.n_core, 60);
    ASSERT_EQ(th.channels.size(), 6U);
    for (int l = 0; l <= 5; ++l)
    {
        EXPECT_EQ(th.channels[l].l, l);
        ASSERT_EQ(th.channels[l].terms.size(), 1U);
    }
    EXPECT_DOUBLE_EQ(th.channels[4].terms[0].alpha, 11.60902462);
    EXPECT_DOUBLE_EQ(th.channels[4].terms[0].coeff, -55.12641906);
    EXPECT_DOUBLE_EQ(th.channels.back().terms[0].coeff, 0);
    EXPECT_THROW(EcpPotential(molrs::Element::Th, "def2-ECP"), std::runtime_error);
    EXPECT_THROW(EcpPotential(molrs::Element::Lu, family), std::runtime_error);
}
