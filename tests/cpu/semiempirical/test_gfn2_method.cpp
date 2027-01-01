#include "atomiverse/cpu/semiempirical/gfn2_method.h"

#include <gtest/gtest.h>

namespace ATV::cpu::semiempirical
{

TEST(GFN2, ConstructorExposesEvaluatorAndBoundaryProtocols)
{
    const GFN2 cluster;
    EXPECT_EQ(cluster.qm_evaluator_name(), "gfn2");
    EXPECT_FALSE(cluster.provides_system_stress());
    EXPECT_EQ(cluster.as_neighbor_consumer(), &cluster);
    EXPECT_EQ(cluster.neighbor_list_mode(), NeighborListMode::Full);

    const GFN2 lattice(0, 1, DftbBoundary::lattice);
    EXPECT_TRUE(lattice.provides_system_stress());
    EXPECT_EQ(lattice.as_neighbor_consumer(), &lattice);
    EXPECT_EQ(lattice.neighbor_list_mode(), NeighborListMode::Full);
}

} // namespace ATV::cpu::semiempirical
