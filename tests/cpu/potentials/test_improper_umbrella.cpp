#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/improper_umbrella.h"
#include <gtest/gtest.h>
#include <numbers>
using namespace ATV;

class ImproperUmbrella : public testing::Test
{
  protected:
    cpu::Frame frame{4};
    cpu::Context ctx;
    cpu::ImproperUmbrella pot{{2}, {0}};
    void SetUp() override
    {
        frame.box = cpu::Box::cubic(40);
        frame.span(kAtom_x)[1] = 1;
        frame.span(kAtom_y)[2] = 1;
        frame.span(kAtom_x)[3] = 3;
        frame.span(kAtom_z)[3] = 4;
        frame.rebuild_tag_index(0, 4);
        frame.add_improper(0, 1, 2, 3, 0);
        pot.build({ctx, frame});
    }
    void TearDown() override { pot.destroy({ctx, frame}); }
};
TEST_F(ImproperUmbrella, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::ImproperUmbrella({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperUmbrella({1}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperUmbrella({1}, {std::numbers::pi}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperUmbrella({NAN}, {0}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperUmbrella({1}, {INFINITY}), std::invalid_argument);
}
TEST_F(ImproperUmbrella, LaunchRejectsMissingType)
{
    frame.span(kAtom_improper_type)(1, 0) = 1;
    EXPECT_THROW(pot.launch({ctx, frame, 0, 0}), std::runtime_error);
}
TEST_F(ImproperUmbrella, LaunchUsesSignedProjection)
{
    // IL = (3,0,4) gives s = -3/5 and E = 2(1+3/5).
    pot.launch({ctx, frame, 0, 0});
    EXPECT_NEAR(frame.meta.get(kEnergyImproper), 3.2, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[3], -0.256, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fz)[3], 0.192, 1e-12);
    EXPECT_NEAR(frame.meta.get(kStress)[0], -0.768, 1e-12);
}
