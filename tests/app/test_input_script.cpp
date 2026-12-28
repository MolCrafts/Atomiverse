/// @file tests/app/test_input_script.cpp
/// @brief Unit tests of app/atomiverse/input_script.h: the free function
///        `parse_input_script` (native input tokenizer / parser into
///        `InputDeck`; no MD run).
#include "input_script.h"

#include <gtest/gtest.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/unit_system.h"

TEST(InputScript, ParseInputScriptReadsLjDeck)
{
    std::istringstream in("units metal\n"
                          "atom_style atomic\n"
                          "lattice sc 4.0\n"
                          "region box block 0 16 0 16 0 16\n"
                          "create_box 1 box\n"
                          "create_atoms 1 box\n"
                          "mass 1 39.948\n"
                          "pair_style lj/cut 6.8\n"
                          "pair_coeff * * 0.0104 3.4\n"
                          "neighbor 0.5 bin\n"
                          "timestep 1.0\n"
                          "thermo 50\n"
                          "velocity all create 94.4 42\n"
                          "run 20\n");
    const auto d = ATV::app::parse_input_script(in);
    EXPECT_DOUBLE_EQ(d.lattice_a, 4.0);
    EXPECT_TRUE(d.have_region);
    EXPECT_TRUE(d.created_atoms);
    EXPECT_DOUBLE_EQ(d.pair_cut, 6.8);
    EXPECT_DOUBLE_EQ(d.type_pair().eps, 0.0104);
    EXPECT_DOUBLE_EQ(d.type_mass(), 39.948);
    EXPECT_DOUBLE_EQ(d.timestep, 1.0);
    EXPECT_EQ(d.run_steps, 20);
    EXPECT_DOUBLE_EQ(d.velocity_T, 94.4);
}

TEST(InputScript, ParseInputScriptRejectsPairStyleOtherThanLjCut)
{
    std::istringstream in("pair_style eam 1.0\n");
    EXPECT_THROW(ATV::app::parse_input_script(in), std::invalid_argument);
}

TEST(InputScript, ParseInputScriptRejectsUnknownUnits)
{
    std::istringstream in("units unknown\n");
    EXPECT_THROW(ATV::app::parse_input_script(in), std::invalid_argument);
}

namespace
{
const std::string kTwoTypes = "lattice sc 4\n"
                              "region cell block 0 8 0 8 0 8\n"
                              "create_box 2 cell\n"
                              "create_atoms 1 box\n"
                              "pair_style lj/cut 3\n";
}

TEST(InputScript, ParseInputScriptKeepsMassAndPairCoeffPerType)
{
    std::istringstream in(kTwoTypes + "mass 1 40\nmass 2 80\n"
                                      "pair_coeff 1 1 0.5 3\npair_coeff 2 2 0.7 4\n"
                                      "pair_coeff 1 2 0.6 3.5\n");
    const auto d = ATV::app::parse_input_script(in);
    EXPECT_DOUBLE_EQ(d.type_mass(), 40);
    EXPECT_DOUBLE_EQ(d.type_pair().eps, 0.5);
    EXPECT_DOUBLE_EQ(d.type_pair().sigma, 3);
}

TEST(InputScript, TypeMassAndTypePairRejectAMissingType)
{
    std::istringstream in(kTwoTypes + "mass 2 80\npair_coeff 1 2 0.6 3.5\n");
    const auto d = ATV::app::parse_input_script(in);
    EXPECT_THROW((void)d.type_mass(), std::invalid_argument);
    EXPECT_THROW((void)d.type_pair(), std::invalid_argument);
}

// Each line would change the run in the original format, or carries a value
// that the run cannot honour. The error names its line.
TEST(InputScript, ParseInputScriptRefusesWhatItWouldNotHonour)
{
    for (const char* line : {"boundary f f f",
                             "boundary p p s",
                             "dimension 2",
                             "atom_style charge",
                             "lattice sc 4 origin 0 0 0",
                             "lattice fcc 4",
                             "region r2 block 0 1 0 1 0 1",
                             "region cell sphere 0 0 0 1",
                             "create_box 2 cell",
                             "create_atoms 2 box",
                             "create_atoms 3 box",
                             "mass 3 1.0",
                             "mass 1.0",
                             "mass 1 -1",
                             "mass 1 4x",
                             "pair_style lj/cut 3 5",
                             "pair_coeff 1 3 1 1",
                             "pair_coeff * * 1 1 2.5",
                             "pair_coeff 1*2 * 1 1",
                             "neighbor 0.3 nsq",
                             "neighbor 0.3",
                             "neigh_modify delay 5",
                             "newton off",
                             "comm_modify cutoff 10",
                             "processors 2 1 1",
                             "processor 2 1 1",
                             "thermo_style custom step temp",
                             "log out.log",
                             "echo screen",
                             "velocity mobile create 1 42",
                             "velocity all set 0 0 0",
                             "velocity all create 1 42 dist gaussian",
                             "timestep 0",
                             "run 10.5",
                             "run 10 upto",
                             "units metal",
                             "fix 1 all nve"})
    {
        std::istringstream in(kTwoTypes + line + "\n");
        try
        {
            ATV::app::parse_input_script(in);
            ADD_FAILURE() << "accepted: " << line;
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find("line 6: "), std::string::npos) << e.what();
        }
    }
}

TEST(InputScript, ParseInputScriptRefusesCommandsAfterRun)
{
    for (const char* line : {"run 5", "timestep 0.1"})
    {
        std::istringstream in(std::string("run 10\n") + line + "\n");
        EXPECT_THROW(ATV::app::parse_input_script(in), std::invalid_argument);
    }
}

TEST(InputScript, ParseInputScriptGivesEveryUnitStyleItsRunDefinitions)
{
    for (const auto* style : ATV::units::kStyleNames)
    {
        std::istringstream input(std::string("units ") + style + "\n");
        const auto deck = ATV::app::parse_input_script(input);
        EXPECT_EQ(deck.units, ATV::units::parse_style(style));
        EXPECT_DOUBLE_EQ(deck.timestep, ATV::units::from_style(style).dt);
    }
}
