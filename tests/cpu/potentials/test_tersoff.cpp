#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/tersoff.h"
#include <cmath>
#include <gtest/gtest.h>

namespace {
using ATV::cpu::Tersoff;
const std::string record =
    "Si Si Si 3 1 0.6 2 1 -0.4 1\n 1 1 5 3 0.25 2 30 # example\n";

TEST(Tersoff, ConstructorRejectsMalformedOrIncompleteTriples) {
    EXPECT_THROW(Tersoff(record + record, {{14, "Si"}}), std::invalid_argument);
    EXPECT_THROW(Tersoff(record, {{14, "Si"}, {6, "C"}}),
                 std::invalid_argument);
    EXPECT_THROW(Tersoff("Si Si Si 3", {{14, "Si"}}), std::invalid_argument);
    EXPECT_THROW(Tersoff("Si Si Si 2 1 0 2 1 0 1 1 1 1 3 1 1 1", {{14, "Si"}}),
                 std::invalid_argument);
}
TEST(Tersoff, NeighborCutoffAccountsForShift) {
    Tersoff term(record, {{14, "Si"}}, -0.25);
    EXPECT_DOUBLE_EQ(term.neighbor_cutoff(), 3.5);
}

using namespace ATV;

void launch(Tersoff& term, cpu::Frame& frame, bool forces = true,
            bool stress = true) {
    const double cutoff = term.neighbor_cutoff();
    test::PeriodicNeighborFixture fixture(frame, cutoff + .3,
                                          term.declare_ghosts());
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    cpu::md::NeighborList<> list{cutoff, .3, 1, 0, true};
    list.configure_lists(false, true);
    list.build({ctx, frame});
    list.launch({ctx, frame, 0, 0});
    term.build({ctx, frame});
    term.launch({ctx, frame, 0, 0, forces, stress});
    ctx.md.chunk_forces->flush();
    if (forces)
        ctx.md.comm->reverse_comm({ctx, frame, 0, 0});
    term.destroy({ctx, frame});
    list.destroy({ctx, frame});
}

TEST(Tersoff, LaunchDifferentiatesPeriodicTripletForIndependentRequests) {
    Tersoff term(record, {{14, "Si"}}, 0.12);
    auto evaluate = [&](double offset, bool forces, bool stress) {
        cpu::Frame f(3);
        f.box = cpu::Box::cubic(12);
        for (int i = 0; i < 3; ++i) {
            f.span(kAtom_atomic_number)[i] = 14;
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_x)[i] = i == 0 ? .4 : i == 1 ? 10.2 : 1.1 + offset;
            f.span(kAtom_y)[i] = i == 2 ? 6.8 : 4;
            f.span(kAtom_z)[i] = 4;
        }
        launch(term, f, forces, stress);
        return f;
    };
    const double h = 1e-6;
    const auto plus = evaluate(h, false, false),
               minus = evaluate(-h, false, false);
    const double fx =
        (minus.meta.get(kEnergy) - plus.meta.get(kEnergy)) / (2 * h);
    ASSERT_GT(std::abs(fx), 1e-4);
    for (bool forces : {true, false}) {
        auto f = evaluate(0, forces, !forces);
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), f.meta.get(kEnergyPair));
        EXPECT_NEAR(f.span(kAtom_fx)[2], forces ? fx : 0, 1e-8);
        // Only atom 2 is above the centre, so y*Fx gives the symmetric xy virial.
        EXPECT_NEAR(f.meta.get(kStress)[3], forces ? 0 : 2.8 * fx, 3e-8);
    }
}

TEST(Tersoff, LaunchCountsEveryNeighborBeyondScratchCapacity) {
    // Each of 69 directed bonds sees 68 unit contributions and b=1/sqrt(69).
    Tersoff term("Si Si Si 1 1 0 0 1 0 1 1 0 2 3 .25 0 0", {{14, "Si"}});
    cpu::Frame f(70);
    f.box = cpu::Box::cubic(12);
    for (int i = 0; i < 70; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = 14;
        f.span(kAtom_x)[i] = 4 + .02 * i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 4;
    }
    launch(term, f);
    EXPECT_NEAR(f.meta.get(kEnergy), -70 * std::sqrt(69.), 1e-10);
}

TEST(Tersoff, LaunchReducesIsolatedBondsAcrossChunksAtCutoff) {
    Tersoff term(record, {{14, "Si"}});
    // 16^3 centres exercise two ForcePass chunks on the CPU test preset.
    constexpr int n = 4096;
    for (double r : {2., 3.25 - 1e-6, 3.25}) {
        cpu::Frame f(n);
        f.box = cpu::Box::cubic(128);
        for (int i = 0; i < n; ++i) {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_atomic_number)[i] = 14;
            f.span(kAtom_x)[i] = 3 + 8 * ((i / 2) % 16) + r * (i % 2);
            f.span(kAtom_y)[i] = 4 + 8 * ((i / 32) % 16);
            f.span(kAtom_z)[i] = 4 + 8 * (i / 512);
        }
        launch(term, f);
        if (r == 2) {
            const double rep = 30 * std::exp(-2 * r), attr = 5 * std::exp(-r);
            EXPECT_NEAR(f.meta.get(kEnergy), n / 2 * (rep - attr), 1e-9);
            for (int i = 0; i < n; ++i)
                EXPECT_NEAR(f.span(kAtom_fx)[i],
                            (i % 2 ? 1 : -1) * (2 * rep - attr), 1e-12);
        } else {
            EXPECT_NEAR(f.meta.get(kEnergy), 0, r == 3.25 ? 0 : 1e-8);
            EXPECT_NEAR(f.span(kAtom_fx)[0], 0, r == 3.25 ? 0 : 4e-6);
        }
    }
}
} // namespace
