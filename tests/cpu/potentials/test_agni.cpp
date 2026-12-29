#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/agni.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::AGNI;

const std::string model = R"(generation 1
n_elements 1
element Al
interaction Al
Rc 5
eta 0.125 0.6
sigma 1
b 0
n_train 3
endVar
0 0.5 0 0 1
1 -0.5 0 0 -1
2 0 0 0 0
)";

TEST(AGNI, LaunchAddsOnlyThePeriodicCentreForce)
{
    // LAMMPS 22 Jul 2025 Update 4, units metal, pair_style agni, model above,
    // Al at (0.5,4,5) and (18,4,5) in a periodic 20 A cube, run 0, gather_atoms("f",1,3).
    constexpr double pin = 0.1972101751046894;
    AGNI term(model, {{13, "Al"}});
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 13;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_x)[i] = i ? 18 : .5;
        f.span(kAtom_y)[i] = 4;
        f.span(kAtom_z)[i] = 5;
        f.span(kAtom_fx)[i] = 1;
    }
    test::PeriodicNeighborFixture fixture(f, 5.3, term.declare_ghosts());
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    cpu::NeighborList<> list{5, .3, 1, 0, true};
    list.configure_lists(false, true);
    list.build({ctx, f});
    list.launch({ctx, f, 0, 0});
    term.build({ctx, f});
    term.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 1);
    term.launch({ctx, f, 0, 0, true, true});
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(f.span(kAtom_fx)[i] - 1, i ? -pin : pin, 1e-8 * pin);
        EXPECT_EQ(f.span(kAtom_fy)[i], 0);
        EXPECT_EQ(f.span(kAtom_fz)[i], 0);
    }
    term.destroy({ctx, f});
    list.destroy({ctx, f});
}
} // namespace
