#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/minimize/internal/escape_minimum.h"
#include <gtest/gtest.h>

namespace ATV::cpu::minimizer
{
TEST(EscapeMinimum, VerdictCountsConfirmedValleysAndSavesLastPlateauSample)
{
    Frame f(1);
    Context ctx{};
    ConvergenceMetrics metrics{};
    LoopState state{0, f, ctx, metrics};
    f.meta.get(kEnergy) = 3;
    internal::EscapeMinimum stop(2, f);
    for (double energy : {2., 1., 2., 2., 1., 2., 3., 1., 1.})
    {
        f.meta.get(kEnergy) = energy;
        f.span(kAtom_x)[0] = ++state.iteration;
        EXPECT_EQ(stop.verdict(state), Verdict::Continue);
    }
    f.meta.get(kEnergy) = 2;
    f.span(kAtom_x)[0] = 10;
    EXPECT_EQ(stop.verdict(state), Verdict::Stop);
    EXPECT_EQ(stop.valley[0], 9);
}
} // namespace ATV::cpu::minimizer
