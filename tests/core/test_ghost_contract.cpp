/// @file tests/core/test_ghost_contract.cpp
/// @brief Unit tests of core/ghost_contract.h: the `GhostField` factories
///        (`read_stable`, `read_each_step`, `reduce_to_owner`), the class
///        `GhostContract` (`declare` and its merge / conflict rules,
///        `operator==`, iteration order) and the free function
///        `base_fields::engine_contract`.

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/ghost_contract.h"

using namespace ATV;

namespace {

GhostContract folded(std::span<const GhostField> fields) {
    GhostContract c;
    c.declare(fields);
    return c;
}

} // namespace

// ── GhostField ────────────────────────────────────────────────────────────

TEST(GhostField, ReadEachStepDeclaresOneStepFreshRead) {
    constexpr std::array table = {
        GhostField::read_each_step("moving", ColDType::Storage, 1, "test"),
    };
    const GhostContract c = folded(table);
    ASSERT_EQ(c.size(), 1u);
    EXPECT_EQ(c.find("moving")->access, GhostAccess::read);
    EXPECT_EQ(c.find("moving")->freshness, Freshness::step);
}

/// The weaker guarantee is the cheaper one: a field that does not change
/// while a ghost lives says so, and the compile step keeps it off the
/// per-step pass.
TEST(GhostField, ReadStableDeclaresStableFreshness) {
    constexpr std::array table = {
        GhostField::read_stable("fixed_param", ColDType::Storage, 1, "test"),
    };
    EXPECT_EQ(folded(table).find("fixed_param")->freshness, Freshness::stable);
}

/// A reduction is the other axis entirely — ghost→owner data flow, with no
/// freshness to state. Keeping it out of the freshness vocabulary is why
/// there is no single enum spanning `stable`, `step` and "force".
TEST(GhostField, ReduceToOwnerDeclaresReduceAccess) {
    constexpr std::array table = {
        GhostField::reduce_to_owner("tally", ColDType::Acc, 1, "test"),
    };
    EXPECT_EQ(folded(table).find("tally")->access, GhostAccess::reduce);
}

// ── GhostContract ─────────────────────────────────────────────────────────

/// Duplicate declarations collapse — two components asking for the same
/// column must not put it on a wire twice. An identical redeclaration is
/// normal, not a conflict.
TEST(GhostContract, DeclareCollapsesIdenticalRedeclarationWithoutConflict) {
    constexpr std::array table = {
        GhostField::read_stable("charge", ColDType::Storage, 1, "test"),
        GhostField::read_stable("charge", ColDType::Storage, 1, "test"),
        GhostField::read_stable("type", ColDType::Int, 1, "test"),
    };
    const GhostContract c = folded(table);
    EXPECT_EQ(c.size(), 2u);
    EXPECT_TRUE(c.contains("charge"));
    EXPECT_TRUE(c.contains("type"));
    EXPECT_FALSE(c.contains("mass"));

    constexpr std::array two_declarers = {
        GhostField::read_stable("charge", ColDType::Storage, 1, "CoulLong"),
        GhostField::read_stable("charge", ColDType::Storage, 1,
                                "PairLJCutCoulLong"),
    };
    const GhostContract d = folded(two_declarers);
    EXPECT_TRUE(d.conflicts().empty());
    EXPECT_EQ(d.size(), 1u);
    // provenance keeps the first declarer, which is who the error will name
    EXPECT_EQ(d.find("charge")->required_by, "CoulLong");
}

/// Two components asking for the same field merge, and the STRICTER
/// guarantee wins — in either declaration order, so the folded contract is
/// the same on every rank whatever the Plan order happens to be.
TEST(GhostContract, DeclareKeepsStricterFreshnessInEitherOrder) {
    constexpr std::array lax_first = {
        GhostField::read_stable("shared", ColDType::Storage, 1, "A"),
        GhostField::read_each_step("shared", ColDType::Storage, 1, "B"),
    };
    constexpr std::array strict_first = {
        GhostField::read_each_step("shared", ColDType::Storage, 1, "B"),
        GhostField::read_stable("shared", ColDType::Storage, 1, "A"),
    };
    EXPECT_EQ(folded(lax_first).find("shared")->freshness, Freshness::step);
    EXPECT_EQ(folded(strict_first).find("shared")->freshness, Freshness::step);
}

/// One column cannot be both directions. A field read by one component and
/// accumulated by another is a modelling contradiction.
TEST(GhostContract, DeclareRecordsConflictForOppositeDirectionsOnOneColumn) {
    constexpr std::array table = {
        GhostField::read_stable("both_ways", ColDType::Acc, 1, "Reader"),
        GhostField::reduce_to_owner("both_ways", ColDType::Acc, 1, "Tallier"),
    };
    const GhostContract c = folded(table);
    ASSERT_EQ(c.conflicts().size(), 1u);
    EXPECT_EQ(c.conflicts()[0].field, "both_ways");
    EXPECT_NE(c.conflicts()[0].reason.find("two columns"), std::string::npos);
}

TEST(GhostContract, DeclareRecordsDtypeConflictAndKeepsFirstDeclaration) {
    constexpr std::array table = {
        GhostField::read_stable("charge", ColDType::Storage, 1, "CoulLong"),
        GhostField::read_stable("charge", ColDType::Int, 1, "SomethingElse"),
    };
    const GhostContract c = folded(table);
    ASSERT_EQ(c.conflicts().size(), 1u);
    EXPECT_EQ(c.conflicts()[0].field, "charge");
    EXPECT_NE(c.conflicts()[0].reason.find("CoulLong"), std::string::npos);
    // and the first declaration stands; the contract is not silently merged
    EXPECT_EQ(c.size(), 1u);
    EXPECT_EQ(c.find("charge")->dtype, ColDType::Storage);
}

/// Order is declaration order, and equality is order-sensitive: two ranks
/// must agree on the wire ORDER, not merely on the membership.
TEST(GhostContract, OperatorEqualsIsSensitiveToDeclarationOrder) {
    constexpr std::array xyz = {
        GhostField::read_each_step("x", ColDType::Storage, 1, "t"),
        GhostField::read_each_step("y", ColDType::Storage, 1, "t"),
        GhostField::read_each_step("z", ColDType::Storage, 1, "t"),
    };
    constexpr std::array yxz = {
        GhostField::read_each_step("y", ColDType::Storage, 1, "t"),
        GhostField::read_each_step("x", ColDType::Storage, 1, "t"),
        GhostField::read_each_step("z", ColDType::Storage, 1, "t"),
    };
    EXPECT_EQ(folded(xyz), folded(xyz));
    EXPECT_NE(folded(xyz), folded(yxz));

    std::vector<std::string_view> got;
    for (const GhostField& f : folded(xyz))
        got.push_back(f.name);
    EXPECT_EQ(got, (std::vector<std::string_view>{"x", "y", "z"}));
}

/// Positions are read at step freshness regardless of what any component
/// says — producing current ghost positions is what the halo is for. Mirrors
/// LAMMPS' `default_comm = {"x"}`. Identity does not change while a ghost
/// lives; forces travel the other way. The force-field type is not an engine
/// field.
TEST(GhostContract, EngineContractSplitsByAxis) {
    const GhostContract c = base_fields::engine_contract();
    ASSERT_TRUE(c.contains("x"));
    EXPECT_EQ(c.find("x")->freshness, Freshness::step);
    ASSERT_TRUE(c.contains("tag"));
    EXPECT_EQ(c.find("tag")->freshness, Freshness::stable);
    EXPECT_FALSE(c.contains("type"));
    EXPECT_FALSE(c.contains("atomic_number"));
    ASSERT_TRUE(c.contains("fx"));
    EXPECT_EQ(c.find("fx")->access, GhostAccess::reduce);
    // and NOT the two the old global table shipped with no consumer
    EXPECT_FALSE(c.contains("mass"));
    EXPECT_FALSE(c.contains("vx"));
}
