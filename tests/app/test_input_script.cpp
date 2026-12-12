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

TEST(InputScript, ParseInputScriptReadsLjDeck) {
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
    EXPECT_TRUE(d.have_pair);
    EXPECT_DOUBLE_EQ(d.pair_cut, 6.8);
    EXPECT_DOUBLE_EQ(d.pair_eps, 0.0104);
    EXPECT_DOUBLE_EQ(d.timestep, 1.0);
    EXPECT_EQ(d.run_steps, 20);
    EXPECT_DOUBLE_EQ(d.velocity_T, 94.4);
}

TEST(InputScript, ParseInputScriptRejectsPairStyleOtherThanLjCut) {
    std::istringstream in("pair_style eam 1.0\n");
    EXPECT_THROW(ATV::app::parse_input_script(in), std::invalid_argument);
}

TEST(InputScript, ParseInputScriptRejectsUnknownUnits) {
    std::istringstream in("units unknown\n");
    EXPECT_THROW(ATV::app::parse_input_script(in), std::invalid_argument);
}

TEST(InputScript, ParseInputScriptGivesEveryUnitStyleItsRunDefinitions) {
    for (const auto* style : ATV::units::kStyleNames) {
        std::istringstream input(std::string("units ") + style + "\n");
        const auto deck = ATV::app::parse_input_script(input);
        EXPECT_EQ(deck.units, ATV::units::parse_style(style));
        EXPECT_DOUBLE_EQ(deck.timestep, ATV::units::from_style(style).dt);
    }
}
