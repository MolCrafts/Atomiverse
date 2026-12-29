#include <gtest/gtest.h>

#include "atomiverse/cpu/path/internal/image_forces.h"

#include "../../../support/model_surfaces.h"

namespace
{
using namespace ATV;
using cpu::path::internal::ImageForces;
using cpu::path::internal::StaticForces;

TEST(ImageForces, LaunchUsesActivePassAndRejectsInvalidIndex)
{
    cpu::Frame initial(1);
    cpu::ReplicaSet band(initial, cpu::IdentityReplication({0., 1.}));
    cpu::Context ctx;
    ctx.path.replicas = &band;
    StaticForces a;
    StaticForces b;
    a.set_evaluator(atv_test::FrameFunction{[](cpu::Frame& f) { f.meta.get(kEnergy) = 1; }});
    b.set_evaluator(atv_test::FrameFunction{[](cpu::Frame& f) { f.meta.get(kEnergy) = 2; }});
    std::array passes{&a, &b};
    ImageForces forces(passes);
    forces.build({ctx, initial});
    for (int i : {1, 0, 1})
    {
        ctx.path.active = i;
        forces.launch({ctx, band.frame(i), slot_of(path::Phase::force), 0});
        EXPECT_EQ(band.frame(i).meta.get(kEnergy), i + 1);
    }
    for (int i : {-1, 2})
    {
        ctx.path.active = i;
        EXPECT_THROW(forces.launch({ctx, initial}), std::logic_error);
    }
    forces.destroy({ctx, initial});
}

TEST(ImageForces, LaunchReusesOnlyInvariantFrozenEndpointsWithinOneRun)
{
    struct Quadratic final : atv_test::FrameFunction
    {
        explicit Quadratic(int& calls)
            : FrameFunction([&calls](cpu::Frame& f) {
                  ++calls;
                  const double x = f.span(kAtom_x)[0];
                  f.meta.get(kEnergy) = f.meta.get(kEnergyBond) = x * x;
                  f.span(kAtom_fx)[0] = -2 * x;
                  f.meta.get(kStress)[0] = -2 * x * x;
              })
        {
        }
        [[nodiscard]] bool trial_invariant() const override { return true; }
        [[nodiscard]] std::optional<md::RespaTerm> respa_term() const override { return md::RespaTerm::bond; }
    };
    cpu::Frame initial(1);
    cpu::ReplicaSet band(initial, cpu::IdentityReplication({0., 1., 2.}));
    cpu::Context ctx;
    ctx.path.replicas = &band;
    int left = 0;
    int middle = 0;
    int right = 0;
    StaticForces a;
    StaticForces b;
    StaticForces c;
    a.set_evaluator(Quadratic(left));
    b.set_evaluator(Quadratic(middle));
    c.set_evaluator(atv_test::FrameFunction{[&right](cpu::Frame& f) { f.meta.get(kEnergy) = ++right; }});
    std::array passes{&a, &b, &c};
    ImageForces forces(passes);
    for (int run = 1; run <= 2; ++run)
    {
        auto& start = band.frame(0);
        start.span(kAtom_x)[0] = run;
        forces.build({ctx, initial});
        for (BigInt step : {0, 1})
        {
            start.meta.get(kEnergy) = start.meta.get(kEnergyBond) = start.meta.get(kStress)[0] = 0;
            start.span(kAtom_fx)[0] = 0;
            for (int i = 0; i < band.size(); ++i)
            {
                ctx.path.active = i;
                forces.launch({ctx, band.frame(i), slot_of(path::Phase::force), step});
            }
            EXPECT_EQ(start.meta.get(kEnergy), run * run);
            EXPECT_EQ(start.meta.get(kEnergyBond), run * run);
            EXPECT_EQ(start.meta.get(kStress)[0], -2 * run * run);
            EXPECT_EQ(start.span(kAtom_fx)[0], -2 * run);
        }
        forces.destroy({ctx, initial});
    }
    EXPECT_EQ(left, 2);
    EXPECT_EQ(middle, 4);
    EXPECT_EQ(right, 4);
}

TEST(ImageForces, BuildRequiresOnePassPerImage)
{
    cpu::Frame initial(1);
    cpu::ReplicaSet band(initial, cpu::IdentityReplication({0., 1.}));
    cpu::Context ctx;
    ctx.path.replicas = &band;
    ImageForces forces({});
    EXPECT_THROW(forces.build({ctx, initial}), std::invalid_argument);
}
} // namespace
