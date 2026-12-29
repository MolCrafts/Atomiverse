#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/elastance_observer.h"
#include <gtest/gtest.h>

using namespace ATV;

TEST(ElastanceObserver, ConstructorRejectsNullSolver)
{
    EXPECT_THROW(cpu::ElastanceObserver(nullptr), std::invalid_argument);
}

TEST(ElastanceObserver, LaunchTracksCoupledSpectrumAndIntegralCapacitance)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(40);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i + 1;
        f.span(kAtom_z)[i] = 18 + 4 * i;
    }
    cpu::Context ctx;
    ctx.units = units::from_style(units::Style::metal);
    cpu::md::ConstPotBO bo(1);
    bo.add_electrode(1, 0);
    bo.add_electrode(2, 1, 1.5);
    cpu::ElastanceObserver obs(&bo);
    bo.build({ctx, f});
    obs.build({ctx, f});
    bo.launch({ctx, f, 0, 0});
    obs.launch({ctx, f, 0, 0});
    EXPECT_NEAR(obs.last_condition(), 1.944092713109559, 1e-12);
    EXPECT_NEAR(obs.last_capacitance(), 0.04646120690863767, 1e-13);
    bo.set_rebuild_matrix_every_step(true);
    f.span(kAtom_z)[1] = 21;
    bo.launch({ctx, f, 0, 1});
    obs.launch({ctx, f, 0, 1});
    EXPECT_GT(obs.last_condition(), 1.944092713109559);
    EXPECT_GT(obs.last_capacitance(), 0.04646120690863767);
}

TEST(ElastanceObserver, LaunchRestrictsIndefiniteSlabToNeutralMode)
{
    cpu::Frame f(2);
    f.box = cpu::Box::orthorhombic(6, 7, 40);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i + 1;
        f.span(kAtom_z)[i] = 10 * i;
    }
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1, .5, 10, 1e-16);
    bo.add_electrode(1, 0);
    bo.add_electrode(2, 1, 1.5);
    cpu::ElastanceObserver obs(&bo);
    bo.build({ctx, f});
    obs.build({ctx, f});
    obs.launch({ctx, f, 0, 0});
    EXPECT_GT(bo.matrix_condition(), 1);
    EXPECT_DOUBLE_EQ(obs.last_condition(), 1);
}
