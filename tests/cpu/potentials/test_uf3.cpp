#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/uf3.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::UF3;
const std::string pair_text = "#UF3 POT UNITS: metal\n2B Si Si 0 3 uk\n4 8\n0 0 0 0 4 4 4 4\n4\n8 0 0 0\n#\n";

TEST(UF3, ConstructorRequiresCompleteTables)
{
    EXPECT_THROW(UF3(pair_text, {{14, "Si"}}), std::invalid_argument);
    EXPECT_THROW(UF3(pair_text + pair_text, {{14, "Si"}}, false), std::invalid_argument);
    EXPECT_THROW(UF3(pair_text, {{14, "Si"}, {6, "Si"}}, false), std::invalid_argument);
    EXPECT_THROW(UF3(pair_text, {{14, "Si"}, {6, "C"}}, false), std::invalid_argument);
}

TEST(UF3, NeighborCutoffExcludesSkin)
{
    UF3 term(pair_text, {{14, "Si"}}, false);
    EXPECT_DOUBLE_EQ(term.neighbor_cutoff(), 4);
}
} // namespace
