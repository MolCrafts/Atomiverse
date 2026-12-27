/// @file tests/cpu/frame/test_frame.cpp
/// @brief Unit tests of `cpu::Frame` and the ghost-contract check functions
///        (cpu/frame/frame.h): schema binding and defaults of the
///        constructor, typed spans, the variable-N row primitives (`grow`,
///        `copy_row`, `acquire_tag`), topology storage, the launch-boundary
///        resolution window, stale-handle detection, the row revision, and
///        `validate_ghosts` / `check_ghosts`.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace {

/// @brief Fill row `i` with distinct, recognizable values keyed by `seed`.
void fill_row(cpu::Frame& frame, int i, double seed) {
    frame.span(kAtom_x)[i] = seed + 0.1;
    frame.span(kAtom_y)[i] = seed + 0.2;
    frame.span(kAtom_z)[i] = seed + 0.3;
    frame.span(kAtom_vx)[i] = seed + 0.4;
    frame.span(kAtom_vy)[i] = seed + 0.5;
    frame.span(kAtom_vz)[i] = seed + 0.6;
    frame.span(kAtom_fx)[i] = seed + 0.7;
    frame.span(kAtom_fy)[i] = seed + 0.8;
    frame.span(kAtom_fz)[i] = seed + 0.9;
    frame.span(kAtom_mass)[i] = seed + 1.0;
    frame.span(kAtom_charge)[i] = seed + 1.1;
    frame.span(kAtom_type)[i] = static_cast<int>(seed);
    frame.span(kAtom_tag)[i] = static_cast<TagInt>(seed) + 100;
    auto image = frame.span(kAtom_image);
    image(i, 0) = 1;
    image(i, 1) = -1;
    image(i, 2) = 2;
}

/// @brief Registry extension column `rho` (one StorageReal per row) that
///        migrates and is exchanged.
const ColKey<StorageReal> kRhoKey{"atoms", "rho", kDynamicFieldId,
                                  ColDType::Storage};

void insert_rho(cpu::Frame& frame) {
    frame.block("atoms").insert(
        "rho", cpu::ColumnSpec{ColDType::Storage, 1, ColGroup::Core, 0,
                               kColMigrate | kColExchange, kDynamicFieldId});
}

/// @brief Four atoms with an improper 0-1-2-3 and its tag index built.
cpu::Frame make_right_angle_improper() {
    cpu::Frame frame(4);
    frame.span(ATV::kAtom_x)[0] = 0.0;
    frame.span(ATV::kAtom_y)[0] = 0.0;
    frame.span(ATV::kAtom_z)[0] = 0.0;
    frame.span(ATV::kAtom_x)[1] = 1.0;
    frame.span(ATV::kAtom_y)[1] = 0.0;
    frame.span(ATV::kAtom_z)[1] = 0.0;
    frame.span(ATV::kAtom_x)[2] = 1.0;
    frame.span(ATV::kAtom_y)[2] = 1.0;
    frame.span(ATV::kAtom_z)[2] = 0.0;
    frame.span(ATV::kAtom_x)[3] = 1.0;
    frame.span(ATV::kAtom_y)[3] = 1.0;
    frame.span(ATV::kAtom_z)[3] = 1.0;
    for (int i = 0; i < 4; ++i) {
        frame.span(ATV::kAtom_mass)[i] = 12.0;
        frame.span(ATV::kAtom_type)[i] = 0;
    }
    frame.box = cpu::Box::cubic(40.0);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    frame.add_improper(0, 1, 2, 3, 0);
    return frame;
}

GhostContract folded(std::span<const GhostField> fields) {
    GhostContract c;
    c.declare(fields);
    return c;
}

} // namespace

// ── Constructor: schema binding and defaults ───────────────────────────────

TEST(Frame, ConstructorBindsEverySchemaColumnOnce) {
    cpu::Frame frame(16385);
    frame.reserve_topology(2, 1, 1, 6);
    std::set<std::string> keys;
    for (const auto& [key, column] : frame.block("atoms").columns()) {
        (void)column;
        EXPECT_TRUE(keys.insert(key).second) << "duplicate schema key " << key;
    }
    EXPECT_EQ(static_cast<int>(frame.block("atoms").columns().size()),
              kAtomFieldCount);
    EXPECT_EQ(static_cast<int>(keys.size()), kAtomFieldCount);
    for (const FieldSpec& spec : kAtomFieldSpecs)
        EXPECT_EQ(keys.count(spec.key), 1u)
            << "missing schema key " << spec.key;
}

// Two columns, one meaning each, both allocated by Frame(n).
TEST(Frame, ConstructorAllocatesDistinctTypeAndSpeciesColumns) {
    cpu::Frame frame(2);
    ASSERT_TRUE(frame.has("atoms", "type"));
    ASSERT_TRUE(frame.has("atoms", "atomic_number"));
    frame.span(kAtom_type)[0] = 3;
    frame.span(kAtom_atomic_number)[0] = 8;
    EXPECT_EQ(frame.span(kAtom_type)[0], 3);
    EXPECT_EQ(frame.span(kAtom_atomic_number)[0], 8);
    EXPECT_NE(kAtom_type.wire_id, kAtom_atomic_number.wire_id);
}

TEST(Frame, ConstructorSeedsIdentityTags) {
    constexpr int n = 16385;
    cpu::Frame frame(n);
    for (int i = 0; i < n; ++i) {
        EXPECT_EQ(frame.span(ATV::kAtom_tag)[i], static_cast<std::int64_t>(i))
            << "tag at index " << i << " should equal i by default";
    }
}

TEST(Frame, ConstructorZerosImage) {
    constexpr int n = 16385;
    cpu::Frame frame(n);
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) {
            EXPECT_EQ(frame.span(ATV::kAtom_image)(i, d),
                      static_cast<ATV::ImageInt>(0))
                << "image(" << i << "," << d << ") should default to 0";
        }
    }
}

// Per-atom SoA fields are sized to capacity `nmax` (LAMMPS DELTA growth,
// floored at 64), not exactly `n`; `image` is a `[nmax, 3]` array with the
// same row count as the other per-atom fields.
TEST(Frame, ConstructorSizesRowsToCapacity) {
    constexpr int n = 37;
    cpu::Frame frame(n);
    EXPECT_GE(frame.capacity(), n);
    EXPECT_EQ(frame.block("atoms").rows(), frame.capacity());
    EXPECT_EQ(frame.span(ATV::kAtom_image).cols(), 3);
}

/// Every per-term energy scalar and both stress tensors of the typed meta
/// block start at zero.
TEST(Frame, ConstructorZerosEnergyAndStressMeta) {
    cpu::Frame frame;
    EXPECT_EQ(frame.meta.get(kEnergy), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyPair), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyBond), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyAngle), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyDihedral), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyImproper), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyChargingWork), 0.0);
    EXPECT_EQ(frame.meta.get(kKinetic), 0.0);
    EXPECT_EQ(frame.meta.get(kConserved), 0.0);
    const auto& stress = frame.meta.get(kStress);
    const auto& stress_kinetic = frame.meta.get(kStressKinetic);
    for (int k = 0; k < 6; ++k) {
        EXPECT_EQ(stress[static_cast<std::size_t>(k)], 0.0);
        EXPECT_EQ(stress_kinetic[static_cast<std::size_t>(k)], 0.0);
    }
}

// ── reserve_topology / has / span ──────────────────────────────────────────

TEST(Frame, ReserveTopologySetsTopologyColumnWidths) {
    cpu::Frame frame(4);
    frame.reserve_topology(2, 1, 1, 6);
    const auto refs = frame.block("atoms").resolve_columns();
    ASSERT_EQ(static_cast<int>(refs.size()), kAtomFieldCount);
    for (const auto& ref : refs) {
        int expected = 1;
        if (ref.key == "image" || ref.key == "nspecial")
            expected = 3;
        else if (ref.key == "bond_atom" || ref.key == "bond_type")
            expected = 2;
        else if (ref.key == "angle_atom")
            expected = 2;
        else if (ref.key == "angle_type")
            expected = 1;
        else if (ref.key == "dihedral_atom")
            expected = 3;
        else if (ref.key == "dihedral_type")
            expected = 1;
        else if (ref.key == "improper_atom")
            expected = 0; // reserve 0 improper
        else if (ref.key == "improper_type")
            expected = 0;
        else if (ref.key == "special")
            expected = 6;
        EXPECT_EQ(ref.cols, expected) << ref.key;
    }
}

TEST(Frame, HasTracksLazyTopologyColumns) {
    cpu::Frame frame(3);
    EXPECT_TRUE(frame.has("atoms", "x"));
    EXPECT_TRUE(frame.has("atoms", "num_bond")); // counts always present
    EXPECT_TRUE(frame.has("atoms", "bond_atom"));
    EXPECT_EQ(frame.span(kAtom_bond_atom).cols(), 0); // initially zero-width
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 3);
    frame.add_bond(0, 1, 1);
    EXPECT_TRUE(frame.has("atoms", "bond_atom"));
    EXPECT_FALSE(frame.has("atoms", "rho"));
    EXPECT_FALSE(frame.has("bonds", "x"));
}

TEST(Frame, SpanResolvesTypedColumns) {
    cpu::Frame frame(3);
    auto x = frame.span(kAtom_x);
    x[1] = StorageReal(4.5);
    EXPECT_EQ(frame.span(ATV::kAtom_x)[1], StorageReal(4.5)); // same storage

    auto img = frame.span(kAtom_image);
    EXPECT_EQ(img.cols(), 3);
    img(2, 1) = 7;
    EXPECT_EQ(frame.span(ATV::kAtom_image)(2, 1), 7);
}

TEST(Frame, SpanRejectsUnknownKeyAndWrongType) {
    cpu::Frame frame(2);
    EXPECT_THROW(frame.span(ColKey<StorageReal>{
                     "atoms", "nope", kDynamicFieldId, ColDType::Storage}),
                 cpu::column_error);
    EXPECT_THROW(
        frame.span(ColKey<int>{"atoms", "x", kDynamicFieldId, ColDType::Int}),
        cpu::column_error);
    EXPECT_THROW(frame.span(ColKey<StorageReal>{"bonds", "x", kDynamicFieldId,
                                                ColDType::Storage}),
                 cpu::column_error);
}

// ── A left-out identity column ─────────────────────────────────────────────

/// A left-out identity column throws the how-to on read.
TEST(Frame, SpanOfErasedColumnThrowsHowTo) {
    cpu::Frame frame(2);
    frame.block("atoms").erase(kAtom_atomic_number.key);
    try {
        (void)frame.span(kAtom_atomic_number);
        FAIL() << "a removed species column must not read";
    } catch (const cpu::column_error& e) {
        EXPECT_NE(std::string(e.what()).find("atoms.atomic_number"),
                  std::string::npos)
            << e.what();
    }
}

/// ...stays out of a structural clone...
TEST(Frame, CloneStructureKeepsErasedColumnOut) {
    cpu::Frame frame(2);
    frame.block("atoms").erase(kAtom_atomic_number.key);
    const cpu::Frame clone = frame.clone_structure(4);
    EXPECT_FALSE(clone.has("atoms", "atomic_number"));
    EXPECT_TRUE(clone.has("atoms", "type"));
}

/// ...and comes back zero-filled through insert_field.
TEST(Frame, InsertFieldRestoresErasedColumnZeroFilled) {
    cpu::Frame frame(2);
    frame.block("atoms").erase(kAtom_atomic_number.key);
    frame.insert_field(AtomFieldId::atomic_number);
    ASSERT_TRUE(frame.has("atoms", "atomic_number"));
    EXPECT_EQ(frame.span(kAtom_atomic_number)[1], 0);
    frame.insert_field(AtomFieldId::atomic_number); // present: a no-op
    EXPECT_TRUE(frame.has("atoms", "atomic_number"));
}

// ── grow / set_nlocal ──────────────────────────────────────────────────────

TEST(Frame, GrowPreservesLiveRowsAndZeroesTail) {
    // Regression pin for a real data-loss bug: grow() trusted
    // xt::xtensor::resize to keep the prefix, and it does NOT — the first
    // GCMC insertion past the initial capacity (a chunked 64 → 4160 grow)
    // zeroed every live atom, collapsed them onto the origin, and froze the
    // Markov chain on a NaN energy. grow() now reallocates through
    // set_capacity's explicit copy.
    cpu::Frame frame(45); // ctor floors capacity at 64
    for (int i = 0; i < 45; ++i) {
        fill_row(frame, i, 10.0 * i);
        frame.span(kAtom_tag)[i] = 1000 + i;
    }
    const int nmax0 = frame.capacity();
    frame.grow(frame.capacity() + 1); // forces the chunked reallocation
    ASSERT_GT(frame.capacity(), nmax0);
    for (int i = 0; i < 45; ++i) {
        EXPECT_EQ(frame.span(kAtom_x)[i], StorageReal(10.0 * i + 0.1))
            << "row " << i;
        EXPECT_EQ(frame.span(kAtom_vz)[i], StorageReal(10.0 * i + 0.6));
        EXPECT_EQ(frame.span(kAtom_mass)[i], StorageReal(10.0 * i + 1.0));
        EXPECT_EQ(frame.span(kAtom_tag)[i], 1000 + i);
    }
    // The new tail is zeroed, tags identity-seeded (the grow contract).
    EXPECT_EQ(frame.span(kAtom_x)[50], 0.0);
    EXPECT_EQ(frame.span(kAtom_tag)[50], 50);
}

/// A registry extension column survives a chunked reallocation (the probe-4
/// bug class), with a zeroed tail.
TEST(Frame, GrowPreservesExtensionColumn) {
    cpu::Frame frame(3);
    insert_rho(frame);
    EXPECT_TRUE(frame.has("atoms", "rho"));
    auto rho = frame.span(kRhoKey);
    rho[0] = 1.5;
    rho[2] = 2.5;

    frame.grow(frame.capacity() + 1);
    rho = frame.span(kRhoKey);
    EXPECT_EQ(rho[0], StorageReal(1.5));
    EXPECT_EQ(rho[2], StorageReal(2.5));
    EXPECT_EQ(rho[frame.capacity() - 1], StorageReal(0)); // zeroed tail
}

TEST(Frame, SetNlocalUpdatesMetaCount) {
    cpu::Frame frame(5);
    EXPECT_EQ(frame.meta.get(kNLocal), 5);
    frame.set_nlocal(3);
    EXPECT_EQ(frame.meta.get(kNLocal), 3);
}

// ── copy_row ───────────────────────────────────────────────────────────────

TEST(Frame, CopyRowCopiesEveryAtomColumn) {
    cpu::Frame frame(4);
    fill_row(frame, 3, 30.0);
    fill_row(frame, 1, 10.0);

    frame.copy_row(1, 3);

#define EXPECT_COLUMN_COPIED(key)                                              \
    EXPECT_EQ(frame.span(key)[1], frame.span(key)[3])
    EXPECT_COLUMN_COPIED(kAtom_x);
    EXPECT_COLUMN_COPIED(kAtom_y);
    EXPECT_COLUMN_COPIED(kAtom_z);
    EXPECT_COLUMN_COPIED(kAtom_vx);
    EXPECT_COLUMN_COPIED(kAtom_vy);
    EXPECT_COLUMN_COPIED(kAtom_vz);
    EXPECT_COLUMN_COPIED(kAtom_fx);
    EXPECT_COLUMN_COPIED(kAtom_fy);
    EXPECT_COLUMN_COPIED(kAtom_fz);
    EXPECT_COLUMN_COPIED(kAtom_mass);
    EXPECT_COLUMN_COPIED(kAtom_charge);
    EXPECT_COLUMN_COPIED(kAtom_type);
    EXPECT_COLUMN_COPIED(kAtom_tag);
#undef EXPECT_COLUMN_COPIED
    const auto image = frame.span(kAtom_image);
    for (int d = 0; d < 3; ++d)
        EXPECT_EQ(image(1, d), image(3, d));
}

TEST(Frame, CopyRowCopiesExtensionColumn) {
    cpu::Frame frame(3);
    insert_rho(frame);
    auto rho = frame.span(kRhoKey);
    rho[2] = 2.5;
    frame.copy_row(1, 2);
    EXPECT_EQ(rho[1], StorageReal(2.5));
}

TEST(Frame, CopyRowCopiesTopology) {
    cpu::Frame frame(4);
    // Tags are identity by construction; bond 0-3 is owned by atom 0
    // (first endpoint), angle 0-3-2 by its center atom 3.
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 4);
    frame.add_bond(/*ti=*/0, /*tj=*/3, /*type=*/7);
    frame.add_angle(/*ti=*/0, /*tj=*/3, /*tk=*/2, /*type=*/5);

    frame.copy_row(1, 3);

    EXPECT_EQ(frame.span(kAtom_num_angle)[1], frame.span(kAtom_num_angle)[3]);
    EXPECT_EQ(frame.span(kAtom_angle_atom)(1, 0),
              frame.span(kAtom_angle_atom)(3, 0));
    EXPECT_EQ(frame.span(kAtom_angle_atom)(1, 1),
              frame.span(kAtom_angle_atom)(3, 1));
    EXPECT_EQ(frame.span(kAtom_angle_type)(1, 0),
              frame.span(kAtom_angle_type)(3, 0));

    frame.copy_row(2, 0); // bond owner row moves too
    EXPECT_EQ(frame.span(kAtom_num_bond)[2], 1);
    EXPECT_EQ(frame.span(kAtom_bond_atom)(2, 0),
              frame.span(kAtom_bond_atom)(0, 0));
    EXPECT_EQ(frame.span(kAtom_bond_type)(2, 0), 7);
}

TEST(Frame, CopyRowOntoItselfIsNoOp) {
    cpu::Frame frame(2);
    fill_row(frame, 0, 5.0);
    frame.copy_row(0, 0);
    EXPECT_EQ(frame.span(kAtom_x)[0], StorageReal(5.1));
    EXPECT_EQ(frame.span(kAtom_tag)[0], 105);
}

// ── acquire_tag ────────────────────────────────────────────────────────────

TEST(Frame, AcquireTagSeedsPastLiveMaximum) {
    cpu::Frame frame(3);                // identity tags 0,1,2
    frame.span(ATV::kAtom_tag)[1] = 41; // a restart-style sparse tag
    EXPECT_EQ(frame.acquire_tag(), 42);
    EXPECT_EQ(frame.acquire_tag(), 43); // monotonic thereafter
}

TEST(Frame, AcquireTagStaysUniqueAcrossInsertDeleteCycles) {
    // ac-004: 1000 random insert/delete cycles never produce a duplicate
    // tag. Delete = compact-last-into-victim (the GCMC deletion primitive);
    // insert = write a fresh row at nlocal with acquire_tag().
    cpu::Frame frame(8);
    std::mt19937_64 rng(2026u);

    for (int cycle = 0; cycle < 1000; ++cycle) {
        std::uniform_int_distribution<int> coin(0, 1);
        if (frame.nlocal() > 1 && coin(rng)) {
            std::uniform_int_distribution<int> pick(0, frame.nlocal() - 1);
            const int victim = pick(rng);
            frame.copy_row(victim, frame.nlocal() - 1);
            frame.set_nlocal(frame.nlocal() - 1);
        } else {
            const int row = frame.nlocal();
            if (row + 1 > frame.capacity())
                frame.grow(row + 1);
            frame.span(kAtom_tag)[row] = frame.acquire_tag();
            frame.set_nlocal(row + 1);
        }
        std::set<TagInt> seen;
        const auto tags = frame.span(kAtom_tag);
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_TRUE(seen.insert(tags[i]).second)
                << "duplicate tag " << tags[i] << " at cycle " << cycle;
    }
}

// ── Topology ───────────────────────────────────────────────────────────────

TEST(Frame, AddImproperCountsSeparatelyFromDihedrals) {
    auto frame = make_right_angle_improper();
    frame.add_dihedral(0, 1, 2, 3, 0);
    EXPECT_EQ(frame.span(kAtom_num_improper)[1], 1);
    EXPECT_EQ(frame.span(kAtom_num_dihedral)[1], 1);
}

// ── Resolution discipline (ac-003) ──────────────────────────────────────────

TEST(Frame, ResolutionCountCountsSpanAndHasLookups) {
    cpu::Frame frame(2);
    frame.begin_resolution_window(4);
    (void)frame.span(kAtom_x);
    (void)frame.span(kAtom_vx);
    (void)frame.has("atoms", "x");
    EXPECT_EQ(frame.resolution_count(), 3);
    EXPECT_NO_THROW(frame.end_resolution_window("ok_component"));
}

TEST(Frame, EndResolutionWindowThrowsOverBudget) {
    cpu::Frame frame(2);
    frame.begin_resolution_window(2);
    for (int i = 0; i < 5; ++i)
        (void)frame.span(kAtom_x);
    EXPECT_THROW(frame.end_resolution_window("greedy_component"),
                 std::logic_error);
}

// ── Generation-aware stale handles (frame-block-04 ac-010) ─────────────────

TEST(Frame, GrowInvalidatesOutstandingSpans) {
    cpu::Frame frame(2);
    auto x = frame.span(kAtom_x);
    x[0] = 1.0;
    EXPECT_FALSE(x.stale());
    frame.grow(frame.capacity() + 8);
    EXPECT_TRUE(x.stale());
    EXPECT_THROW(x[0], cpu::stale_handle_error);
    // Fresh resolution is valid again.
    auto x2 = frame.span(kAtom_x);
    EXPECT_FALSE(x2.stale());
    EXPECT_EQ(x2[0], StorageReal(1.0));
}

TEST(Frame, BuildSpecialListTraversesAcrossRootPartitions) {
    constexpr int n = 4097;
    cpu::Frame frame(n);
    frame.rebuild_tag_index(0, n);
    frame.grow_bond_per_atom(1);
    for (int row = 0; row < n - 1; ++row)
        frame.add_bond(row, row + 1, 0);
    frame.build_special_list();

    const auto counts = frame.span(kAtom_nspecial);
    const auto values = frame.span(kAtom_special);
    for (int row = 0; row < n; ++row) {
        int slot = 0;
        for (int depth = 1; depth <= 3; ++depth) {
            if (row >= depth)
                EXPECT_EQ(values(row, slot++), row - depth);
            if (row + depth < n)
                EXPECT_EQ(values(row, slot++), row + depth);
            EXPECT_EQ(counts(row, depth - 1), slot);
        }
    }
}

TEST(Frame, AddBondInvalidatesTopologySpans) {
    cpu::Frame frame(2);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 2);
    auto bond_atom = frame.span(kAtom_bond_atom);
    EXPECT_EQ(bond_atom.cols(), 0);
    frame.add_bond(0, 1, 0); // grows topology column width
    EXPECT_TRUE(bond_atom.stale());
    EXPECT_THROW(bond_atom(0, 0), cpu::stale_handle_error);
    auto bond2 = frame.span(kAtom_bond_atom);
    EXPECT_FALSE(bond2.stale());
    EXPECT_GE(bond2.cols(), 1);
}

// ── Row revision ───────────────────────────────────────────────────────────

TEST(Frame, RowRevisionChangesOnRowIdentityNotOnPositions) {
    cpu::Frame f(4);
    const auto r0 = f.row_revision();
    f.span(kAtom_x)[0] = 1.5; // position refresh
    EXPECT_EQ(f.row_revision(), r0);
    f.set_nghost(0);
    const auto r1 = f.row_revision();
    EXPECT_NE(r1, r0);
    f.copy_row(1, 2);
    const auto r2 = f.row_revision();
    EXPECT_NE(r2, r1);
    f.set_nlocal(3);
    EXPECT_NE(f.row_revision(), r2);
    // A different Frame assigned at the same address gets a fresh revision.
    const auto before = f.row_revision();
    f = cpu::Frame(4);
    EXPECT_NE(f.row_revision(), before);
}

// ── validate_ghosts / check_ghosts ─────────────────────────────────────────
//
// The contract-to-Frame relationship is validation, not construction. A
// Frame is a mapping and arrives with whatever its source gave it; the
// contract says what the mounted components need, and a shortfall throws
// with a how-to rather than defaulting to something plausible.

TEST(Frame, CheckGhostsAcceptsFrameCarryingEveryField) {
    cpu::Frame f(4);
    GhostContract c = base_fields::engine_contract();
    constexpr std::array extra = {
        GhostField::read_stable("charge", ColDType::Storage, 1, "test"),
    };
    c.declare(extra);
    EXPECT_NO_THROW(cpu::check_ghosts(c, f, "test"));
}

/// A declared field the Frame does not carry is refused, and the message
/// names it — the systematic form of docs/developer/project-contract.md's
/// per-component rule.
TEST(Frame, CheckGhostsNamesEveryMissingFieldAndHowTo) {
    cpu::Frame f(4);
    constexpr std::array table = {
        GhostField::read_each_step("x", ColDType::Storage, 1, "test"),
        GhostField::read_stable("definitely_not_a_column", ColDType::Storage, 1,
                                "test"),
        GhostField::read_stable("also_missing", ColDType::Storage, 1, "test"),
    };
    try {
        cpu::check_ghosts(folded(table), f, "unit test");
        FAIL() << "a short Frame must be refused";
    } catch (const std::runtime_error& e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("definitely_not_a_column"), std::string::npos);
        EXPECT_NE(what.find("also_missing"), std::string::npos);
        EXPECT_NE(what.find("unit test"), std::string::npos);
        // a how-to, not just an assertion
        EXPECT_NE(what.find("Block::insert"), std::string::npos);
    }
}

/// A field that is present but the WRONG TYPE is the case a bare name list
/// cannot see, and it is the one that corrupts a wire silently rather than
/// loudly.
TEST(Frame, ValidateGhostsReportsWrongDtype) {
    cpu::Frame f(4);
    // charge really is StorageReal in the Frame; declare it as an integer.
    constexpr std::array table = {
        GhostField::read_stable("charge", ColDType::Int, 1, "LiarComponent"),
    };
    const auto errors = cpu::validate_ghosts(folded(table), f);
    ASSERT_EQ(errors.size(), 1u);
    EXPECT_EQ(errors[0].field, "charge");
    EXPECT_EQ(errors[0].required_by, "LiarComponent");
    EXPECT_NE(errors[0].reason.find("StorageReal"), std::string::npos);
}

/// A field present with the wrong WIDTH is reported too — `image` is three
/// components, and something declaring it scalar would read one third of it.
TEST(Frame, ValidateGhostsReportsWrongWidth) {
    cpu::Frame f(4);
    constexpr std::array table = {
        GhostField::read_stable("image", ColDType::Image, 1, "NarrowComponent"),
    };
    const auto errors = cpu::validate_ghosts(folded(table), f);
    ASSERT_EQ(errors.size(), 1u);
    EXPECT_NE(errors[0].reason.find("component(s)"), std::string::npos);
}

/// EVERY problem, not the first — fixing a contract one build at a time is
/// what makes a schema hateful.
TEST(Frame, ValidateGhostsReportsEveryProblemAtOnce) {
    cpu::Frame f(4);
    constexpr std::array table = {
        GhostField::read_each_step("x", ColDType::Storage, 1, "ok"),
        GhostField::read_stable("missing_one", ColDType::Storage, 1, "A"),
        GhostField::read_stable("missing_two", ColDType::Storage, 1, "B"),
        GhostField::read_stable("charge", ColDType::Int, 1, "C"),
    };
    const GhostContract c = folded(table);
    EXPECT_EQ(cpu::validate_ghosts(c, f).size(), 3u);
}

TEST(Frame, AddBondRejectsUnknownEndpoint) {
    cpu::Frame f(4);
    EXPECT_THROW(f.add_bond(0, 99, 1), std::runtime_error);
}

TEST(Frame, BuildSpecialListOrdersUniquePartnersByDistanceThenRow) {
    {
        cpu::Frame frame(6);
        const std::array<TagInt, 6> tags{10, 70, 30, 40, 50, 60};
        for (std::size_t i = 0; i < tags.size(); ++i)
            frame.span(kAtom_tag)[i] = tags[i];
        frame.clear_tag_index();
        frame.rebuild_tag_index(0, 6);
        frame.add_bond(10, 30, 0);
        frame.add_bond(10, 70, 0);
        frame.add_bond(30, 40, 0);
        frame.add_bond(70, 40, 0);
        frame.add_bond(40, 50, 0);
        // Reciprocal records and self edges consume slots in both directions
        // but must never duplicate a shell member or include the root.
        frame.add_bond(50, 40, 0);
        frame.add_bond(50, 50, 0);
        frame.build_special_list();

        const auto counts = frame.span(kAtom_nspecial);
        const auto values = frame.span(kAtom_special);
        EXPECT_EQ(counts(0, 0), 2);
        EXPECT_EQ(counts(0, 1), 3);
        ASSERT_EQ(counts(0, 2), 4);
        for (int i = 0; i < 4; ++i)
            EXPECT_EQ(values(0, i), tags[i + 1]);
        EXPECT_EQ(counts(4, 2), 4);
        EXPECT_EQ(values(4, 3), 10);
        EXPECT_EQ(counts(5, 2), 0);
    }
    {
        cpu::Frame frame(10);
        frame.span(kAtom_tag)[9] = 19;
        frame.span(kAtom_tag)[1] = 11;
        frame.clear_tag_index();
        frame.rebuild_tag_index(0, 10);
        frame.add_bond(8, 19, 0);
        // Diamond with a tail. Row 3 is reachable twice and row 6 is too far.
        frame.add_bond(0, 2, 0);
        frame.add_bond(0, 11, 0);
        frame.add_bond(2, 3, 0);
        frame.add_bond(11, 3, 0);
        frame.add_bond(3, 4, 0);
        frame.add_bond(4, 6, 0);
        frame.build_special_list();

        const auto counts = frame.span(kAtom_nspecial);
        const auto values = frame.span(kAtom_special);
        EXPECT_EQ(counts(0, 0), 2);
        EXPECT_EQ(counts(0, 1), 3);
        EXPECT_EQ(counts(0, 2), 4);
        for (int shell = 0; shell < 3; ++shell)
            EXPECT_EQ(counts(8, shell), 1);
        EXPECT_EQ(values(8, 0), 19);
        EXPECT_EQ(values(9, 0), 8);
        EXPECT_EQ(values(0, 0), 11);
        EXPECT_EQ(values(0, 1), 2);
        EXPECT_EQ(values(0, 2), 3);
        EXPECT_EQ(values(0, 3), 4);
        EXPECT_EQ(counts(6, 2), 4);
        EXPECT_EQ(counts(7, 2), 0);
    }
    {
        cpu::Frame frame(7);
        for (int i = 0; i < 7; ++i)
            frame.span(kAtom_tag)[i] = 10 - i;
        frame.clear_tag_index();
        frame.rebuild_tag_index(0, 7);
        // Two routes to 7, a fourth hop to 5, and an isolated atom 4.
        frame.add_bond(10, 8, 0);
        frame.add_bond(10, 9, 0);
        frame.add_bond(8, 7, 0);
        frame.add_bond(9, 7, 0);
        frame.add_bond(7, 6, 0);
        frame.add_bond(6, 5, 0);
        frame.build_special_list();

        const auto counts = frame.span(kAtom_nspecial);
        const auto partners = frame.span(kAtom_special);
        EXPECT_EQ(counts(0, 0), 2);
        EXPECT_EQ(counts(0, 1), 3);
        ASSERT_EQ(counts(0, 2), 4);
        for (int slot = 0; slot < 4; ++slot)
            EXPECT_EQ(partners(0, slot), 9 - slot);
        EXPECT_EQ(counts(5, 2), 4);
        EXPECT_EQ(counts(6, 2), 0);
    }
    {
        cpu::Frame f(8);
        f.rebuild_tag_index(0, f.nlocal());
        // Two paths to row 2, a tail beyond three bonds and an isolated row.
        f.add_bond(0, 4, 1);
        f.add_bond(0, 1, 1);
        f.add_bond(4, 2, 1);
        f.add_bond(1, 2, 1);
        f.add_bond(2, 3, 1);
        f.add_bond(3, 5, 1);
        f.add_bond(4, 6, 1);
        f.build_special_list();

        const auto counts = f.span(kAtom_nspecial);
        const auto partners = f.span(kAtom_special);
        EXPECT_EQ(counts(0, 0), 2);
        EXPECT_EQ(counts(0, 1), 4);
        ASSERT_EQ(counts(0, 2), 5);
        constexpr std::array expected{1, 4, 2, 6, 3};
        for (int i = 0; i < 5; ++i)
            EXPECT_EQ(partners(0, i), expected[i]);
        EXPECT_EQ(counts(7, 2), 0);
    }
    {
        cpu::Frame f(5);
        f.rebuild_tag_index(0, f.nlocal());
        f.add_bond(3, 1, 0);
        f.add_bond(0, 3, 0);
        f.build_special_list();
        const auto counts = f.span(kAtom_nspecial);
        for (int shell = 0; shell < 3; ++shell) {
            EXPECT_EQ(counts(2, shell), 0);
            EXPECT_EQ(counts(3, shell), 2);
            EXPECT_EQ(counts(1, shell), shell == 0 ? 1 : 2);
        }
        const auto partners = f.span(kAtom_special);
        EXPECT_EQ(partners(3, 0), 0);
        EXPECT_EQ(partners(3, 1), 1);
    }
    {
        cpu::Frame frame(8);
        for (int i = 0; i < 8; ++i)
            frame.span(kAtom_tag)[i] = 80 - 10 * i;
        frame.rebuild_tag_index(0, 8);
        // Two paths to 50, a fourth shell at 20 and an isolated atom at 10.
        frame.add_bond(80, 60, 0);
        frame.add_bond(80, 70, 0);
        frame.add_bond(70, 40, 0);
        frame.add_bond(70, 50, 0);
        frame.add_bond(60, 50, 0);
        frame.add_bond(50, 30, 0);
        frame.add_bond(30, 20, 0);
        frame.build_special_list();

        const auto counts = frame.span(kAtom_nspecial);
        const auto values = frame.span(kAtom_special);
        EXPECT_EQ(counts(0, 0), 2);
        EXPECT_EQ(counts(0, 1), 4);
        EXPECT_EQ(counts(0, 2), 5);
        for (int i = 0; i < 5; ++i)
            EXPECT_EQ(values(0, i), 70 - 10 * i);
        EXPECT_EQ(counts(6, 2), 4);
        EXPECT_EQ(counts(7, 2), 0);
    }
}

TEST(Frame, AddAngleRejectsUnknownEndpoint) {
    cpu::Frame f(4);
    EXPECT_THROW(f.add_angle(0, 99, 2, 1), std::runtime_error);
}

TEST(Frame, AddDihedralRejectsUnknownEndpoint) {
    cpu::Frame f(4);
    EXPECT_THROW(f.add_dihedral(99, 1, 2, 3, 1), std::runtime_error);
}

TEST(Frame, AddImproperRejectsUnknownEndpoint) {
    cpu::Frame f(4);
    EXPECT_THROW(f.add_improper(0, 1, 2, 99, 1), std::runtime_error);
}
