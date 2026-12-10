/// @file tests/core/test_stage.cpp
/// @brief Unit tests of the free functions of core/stage.h over the
///        self-consistency phase enums (`scf::Phase`, `nddo::Phase`,
///        `scc::Phase`, `gpw::Phase`, `pw::Phase`): `kind_of`, `slot_of`,
///        `slot_count`, `phase_names` and `make_binding`.

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"

using namespace ATV;

TEST(Stage, KindOfRoutesSelfConsistencyPhasesToScf) {
    // ADL tag dispatch, exactly like evaluate::kind_of.
    EXPECT_EQ(kind_of(scf::Phase::fock), PhaseKind::SCF);
    EXPECT_EQ(kind_of(scf::Phase::check), PhaseKind::SCF);
    static_assert(kind_of(scf::Phase::fock) == PhaseKind::SCF,
                  "every scf::Phase routes to PhaseKind::SCF");
    EXPECT_EQ(nddo::kind_of(nddo::Phase{}), PhaseKind::SCF);
    EXPECT_EQ(scc::kind_of(scc::Phase{}), PhaseKind::SCF);
    EXPECT_EQ(gpw::kind_of(gpw::Phase{}), PhaseKind::SCF);
    EXPECT_EQ(pw::kind_of(pw::Phase{}), PhaseKind::SCF);
}

TEST(Stage, SlotOfOrdersSelfConsistencyPhases) {
    // Driver-like phase order frozen for the private cycle.
    EXPECT_EQ(slot_of(scf::Phase::fock), 0);
    EXPECT_EQ(slot_of(scf::Phase::mix), 1);
    EXPECT_EQ(slot_of(scf::Phase::diagonalize), 2);
    EXPECT_EQ(slot_of(scf::Phase::density), 3);
    EXPECT_EQ(slot_of(scf::Phase::check), 4);

    // SCC iteration: shift -> diagonalize -> charges -> mix -> check.
    EXPECT_EQ(slot_of(scc::Phase::shift), 0);
    EXPECT_EQ(slot_of(scc::Phase::diagonalize), 1);
    EXPECT_EQ(slot_of(scc::Phase::charges), 2);
    EXPECT_EQ(slot_of(scc::Phase::mix), 3);
    EXPECT_EQ(slot_of(scc::Phase::check), 4);
}

TEST(Stage, SlotCountCountsPhasesOfEachSelfConsistencyEnum) {
    EXPECT_EQ(slot_count<scf::Phase>(), 5);
    EXPECT_EQ(slot_count<nddo::Phase>(), 4);
    EXPECT_EQ(slot_count<scc::Phase>(), 5);
    EXPECT_EQ(slot_count<gpw::Phase>(), 5);
    EXPECT_EQ(slot_count<pw::Phase>(), 5);
}

TEST(Stage, PhaseNamesListsSelfConsistencyPhasesInSlotOrder) {
    const std::vector<std::string> nddo_names =
        nddo::phase_names(nddo::Phase{});
    ASSERT_EQ(nddo_names.size(), 4u);
    EXPECT_EQ(nddo_names[0], "diagonalize");
    EXPECT_EQ(nddo_names[1], "density");
    EXPECT_EQ(nddo_names[2], "fock");
    EXPECT_EQ(nddo_names[3], "check");

    const std::vector<std::string> scc_names = scc::phase_names(scc::Phase{});
    ASSERT_EQ(scc_names.size(), 5u);
    EXPECT_EQ(scc_names[0], "shift");
    EXPECT_EQ(scc_names[1], "diagonalize");
    EXPECT_EQ(scc_names[2], "charges");
    EXPECT_EQ(scc_names[3], "mix");
    EXPECT_EQ(scc_names[4], "check");
}

TEST(Stage, MakeBindingCarriesScfKindSlotAndOrder) {
    // make_binding fuses the discriminant with the slot so the two can never disagree.
    const DefaultBinding b = make_binding(scf::Phase::fock, 0);
    EXPECT_EQ(b.kind, PhaseKind::SCF);
    EXPECT_EQ(b.phase, slot_of(scf::Phase::fock));
    EXPECT_EQ(b.order, 0);
    static_assert(make_binding(scf::Phase::fock, 0).kind == PhaseKind::SCF,
                  "the SCF workflow discriminant travels with the binding");
}
