#include "atomiverse/cpu/minimize/sd.h"
#include "mpi/minimize/rank_collective_helpers.h"

using namespace ATV;

TEST(SteepestDescent, BuildRejectsOneInvalidMobileMassOnEveryRank) {
    atv_test::minimize::WorldContext world;
    cpu::Frame frame(1);
    frame.span(kAtom_mass)[0] = world.context.mpi_rank == 0 ? 0 : 1;
    cpu::minimizer::SteepestDescent sd(1);
    EXPECT_THROW(sd.build({world.context, frame}), std::invalid_argument);
}
