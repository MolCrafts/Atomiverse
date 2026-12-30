#include "atomiverse/cpu/vibration/atomic_masses.h"
#include "support/reference.h"

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
using ATV::cpu::vib::element_symbol;
using ATV::cpu::vib::mass_amu;

// Meija et al., Atomic weights of the elements 2013, doi:10.1515/pac-2015-0305.
// Ascending Z, uncertainty omitted. Conventional weights for H, Li, B, C,
// N, O, Mg, Si, S, Cl, Br and Tl. No isotope mass numbers.
TEST(AtomicMasses, MassAmuMatchesStandardWeights)
{
    const auto weights = atv_test::Reference::load<std::vector<double>>("vibration_iupac2013");
    std::size_t i = 0;
    for (int z = 1; z <= 92; ++z)
    {
        if (z == 43 || z == 61 || (z >= 84 && z <= 89))
            continue;
        EXPECT_EQ(mass_amu(z), weights.at(i++)) << "Z=" << z;
    }
    EXPECT_EQ(i, weights.size());
    EXPECT_EQ(mass_amu(26), 55.845);
    EXPECT_EQ(mass_amu(29), 63.546);
    EXPECT_EQ(mass_amu(35), 79.904);
    EXPECT_EQ(mass_amu(53), 126.90447);
    EXPECT_EQ(mass_amu(79), 196.966569);
}

TEST(AtomicMasses, ElementSymbolMatchesStandardWeights)
{
    EXPECT_EQ(element_symbol(1), "H");
    EXPECT_EQ(element_symbol(18), "Ar");
    EXPECT_EQ(element_symbol(19), "K");
    EXPECT_EQ(element_symbol(26), "Fe");
    EXPECT_EQ(element_symbol(29), "Cu");
    EXPECT_EQ(element_symbol(35), "Br");
    EXPECT_EQ(element_symbol(42), "Mo");
    EXPECT_EQ(element_symbol(44), "Ru");
    EXPECT_EQ(element_symbol(53), "I");
    EXPECT_EQ(element_symbol(60), "Nd");
    EXPECT_EQ(element_symbol(62), "Sm");
    EXPECT_EQ(element_symbol(79), "Au");
    EXPECT_EQ(element_symbol(83), "Bi");
    EXPECT_EQ(element_symbol(90), "Th");
    EXPECT_EQ(element_symbol(92), "U");
}

constexpr int unsupported[] = {std::numeric_limits<int>::min(), -1, 0, 43, 61, 84, 85, 86, 87, 88, 89};

TEST(AtomicMasses, MassAmuRejectsMissingWeights)
{
    for (int z : unsupported)
        EXPECT_THROW(mass_amu(z), std::invalid_argument);
    for (int z = 93; z <= 119; ++z)
        EXPECT_THROW(mass_amu(z), std::invalid_argument);
    EXPECT_THROW(mass_amu(std::numeric_limits<int>::max()), std::invalid_argument);
}

TEST(AtomicMasses, ElementSymbolRejectsMissingWeights)
{
    for (int z : unsupported)
        EXPECT_THROW(element_symbol(z), std::invalid_argument);
    for (int z = 93; z <= 119; ++z)
        EXPECT_THROW(element_symbol(z), std::invalid_argument);
    EXPECT_THROW(element_symbol(std::numeric_limits<int>::max()), std::invalid_argument);
}
} // namespace
