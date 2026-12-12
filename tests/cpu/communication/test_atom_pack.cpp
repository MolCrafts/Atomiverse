/// @file tests/cpu/communication/test_atom_pack.cpp
/// @brief Unit tests of cpu/communication/atom_pack.h: the compile step
///        `make_wire_plan` (contract in, ColumnRefs out, filtered by pass, in
///        declaration order), `packer_bytes`, and the `PackPlan` verbs
///        (`pack` / `unpack`, `pack_rows` / `accumulate`) on both the
///        field-major and the generic row-major arm, and the exchange wire
///        (`make_exchange_plan`, `pack_row` / `unpack_row`).
///
/// Wire membership is a property of the mounted component set, so the thing
/// worth pinning is the compile step; who declares what is pinned in the
/// potentials' ghost-contract tests. The generic (row-major) arm of each
/// codec is what carries a plugin column put on a wire with a single
/// `Block::insert`; deleting an arm must fail here, serially, naming the
/// codec, rather than as an MPI timeout. No MPI, no halo, no Driver.
///
/// Reference for the reverse fold: LAMMPS `src/atom_vec.cpp`
/// `AtomVec::unpack_reverse` (`f[j][0] += buf[m++]`), baseline
/// `/nobackup/proj/disk/teoroo/personal/jicli594/work/lammps-src` @ 78a7ddf.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/communication/atom_pack.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace {

std::vector<std::string_view> keys_of(const cpu::comm::PackPlan& plan) {
    std::vector<std::string_view> out;
    for (const cpu::ColumnRef& f : plan.fields)
        out.push_back(f.key);
    return out;
}

/// @brief Contract for a wire that carries the base set plus a plugin column —
/// the shape that routes both ends down the generic (row-major) arm.
/// The engine's base declaration plus one plugin column, declared the way
/// the pass under test needs it. `PackKind` picks the pass; the contract
/// itself never names one.
ATV::GhostContract wire_with(std::string_view extra, ColDType dtype, int cols,
                             cpu::comm::PackKind kind) {
    ATV::GhostContract c;
    c.declare(ATV::base_fields::kEngine);
    const ATV::GhostField f =
        kind == cpu::comm::PackKind::Reverse
            ? ATV::GhostField::reduce_to_owner(extra, dtype, cols, "plugin")
        : kind == cpu::comm::PackKind::Comm
            ? ATV::GhostField::read_each_step(extra, dtype, cols, "plugin")
            : ATV::GhostField::read_stable(extra, dtype, cols, "plugin");
    c.declare(std::span<const ATV::GhostField>{&f, 1});
    return c;
}

/// @brief A two-component plugin column on the comm wire — the shape that
/// makes `plan_is_all_scalar` false and routes pack/unpack down the generic
/// row-major arm.
const ColKey<StorageReal> kAux{"atoms", "aux", kDynamicFieldId,
                               ColDType::Storage};

/// @brief A two-component plugin column on the reverse wire.
const ColKey<AccReal> kAuxAcc{"atoms", "aux_acc", kDynamicFieldId,
                              ColDType::Acc};

cpu::Frame frame_with_comm_aux(int n) {
    cpu::Frame f(n);
    f.block("atoms").insert(
        "aux", cpu::ColumnSpec{ColDType::Storage, 2, ColGroup::Core, 0,
                               kColMigrate | kColExchange, kDynamicFieldId});
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_x)[i] = static_cast<StorageReal>(i);
        f.span(kAtom_y)[i] = static_cast<StorageReal>(10 * i);
        f.span(kAtom_z)[i] = static_cast<StorageReal>(100 * i);
        f.span(kAux)(i, 0) = static_cast<StorageReal>(1000 + i);
        f.span(kAux)(i, 1) = static_cast<StorageReal>(-2000 - i);
    }
    return f;
}

/// @brief The reverse wire of a run with no declaring components: the force
/// accumulators the engine folds back regardless.
ATV::GhostContract reverse_contract() {
    return ATV::base_fields::engine_contract();
}

/// @brief Frame with `n` rows and a known force pattern: row i carries
/// (i + 1, 10 * (i + 1), 100 * (i + 1)) eV/A.
cpu::Frame forces_frame(int n) {
    cpu::Frame f(n);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_fx)[i] = static_cast<AccReal>(i + 1);
        f.span(kAtom_fy)[i] = static_cast<AccReal>(10 * (i + 1));
        f.span(kAtom_fz)[i] = static_cast<AccReal>(100 * (i + 1));
    }
    return f;
}

} // namespace

/// Every declared field the pass carries, and nothing else.
TEST(AtomPack, MakeWirePlanSelectsFieldsByPass) {
    cpu::Frame frame(4);
    constexpr std::array table = {
        GhostField::read_each_step("x", ColDType::Storage, 1, "test"),
        GhostField::read_stable("charge", ColDType::Storage, 1, "test"),
    };
    GhostContract c;
    c.declare(table);

    // Border carries every read; refresh carries only the `step` one.
    EXPECT_EQ(keys_of(cpu::comm::make_wire_plan(
                  frame, cpu::comm::PackKind::Border, c)),
              (std::vector<std::string_view>{"x", "charge"}));
    EXPECT_EQ(
        keys_of(cpu::comm::make_wire_plan(frame, cpu::comm::PackKind::Comm, c)),
        (std::vector<std::string_view>{"x"}));
}

/// Declaration order IS wire order. Two ranks must agree on it, so it cannot
/// be re-sorted into table order behind the caller's back.
TEST(AtomPack, MakeWirePlanPreservesDeclarationOrder) {
    cpu::Frame frame(4);
    constexpr std::array fwd = {
        GhostField::read_each_step("x", ColDType::Storage, 1, "test"),
        GhostField::read_each_step("y", ColDType::Storage, 1, "test"),
        GhostField::read_each_step("z", ColDType::Storage, 1, "test"),
    };
    constexpr std::array bwd = {
        GhostField::read_each_step("z", ColDType::Storage, 1, "test"),
        GhostField::read_each_step("y", ColDType::Storage, 1, "test"),
        GhostField::read_each_step("x", ColDType::Storage, 1, "test"),
    };
    GhostContract forwards;
    forwards.declare(fwd);
    GhostContract backwards;
    backwards.declare(bwd);

    EXPECT_EQ(keys_of(cpu::comm::make_wire_plan(
                  frame, cpu::comm::PackKind::Comm, forwards)),
              (std::vector<std::string_view>{"x", "y", "z"}));
    EXPECT_EQ(keys_of(cpu::comm::make_wire_plan(
                  frame, cpu::comm::PackKind::Comm, backwards)),
              (std::vector<std::string_view>{"z", "y", "x"}));
}

/// The engine's base forward wire is the three coordinates — LAMMPS'
/// `comm_x_only`, and 24 B per ghost at the default double storage tier.
TEST(AtomPack, MakeWirePlanOfEngineCommWireIsThreeCoordinates) {
    cpu::Frame frame(4);
    const GhostContract s = base_fields::engine_contract();

    const cpu::comm::PackPlan plan =
        cpu::comm::make_wire_plan(frame, cpu::comm::PackKind::Comm, s);
    EXPECT_EQ(plan.fields.size(), 3u);
    EXPECT_EQ(plan.bytes(1), 3 * sizeof(StorageReal));
    EXPECT_EQ(plan.bytes(8), 8 * 3 * sizeof(StorageReal));
}

/// Adding a declarer widens the wire, and by exactly that field. This is the
/// property the old global table could not express at all.
TEST(AtomPack, MakeWirePlanWidensByEachDeclaredField) {
    cpu::Frame frame(4);
    const GhostContract lean = base_fields::engine_contract();
    GhostContract fat = lean;
    constexpr std::array extra = {
        GhostField::read_stable(kAtom_charge, "CoulLong"),
    };
    fat.declare(extra);

    const auto lean_plan =
        cpu::comm::make_wire_plan(frame, cpu::comm::PackKind::Border, lean);
    const auto fat_plan =
        cpu::comm::make_wire_plan(frame, cpu::comm::PackKind::Border, fat);

    EXPECT_EQ(fat_plan.fields.size(), lean_plan.fields.size() + 1);
    EXPECT_EQ(fat_plan.bytes(1), lean_plan.bytes(1) + sizeof(StorageReal));
}

/// A field the Frame does not carry is refused here too, naming the field and
/// its declarer. `check_ghosts` catches this at build(); reaching the wire
/// with a short Frame means the Frame changed shape afterwards.
TEST(AtomPack, MakeWirePlanRejectsFieldMissingFromFrame) {
    cpu::Frame frame(4);
    constexpr std::array table = {
        GhostField::read_each_step("x", ColDType::Storage, 1, "test"),
        GhostField::read_stable("not_a_column", ColDType::Storage, 1,
                                "GreedyComponent"),
    };
    GhostContract c;
    c.declare(table);

    try {
        (void)cpu::comm::make_wire_plan(frame, cpu::comm::PackKind::Border, c);
        FAIL() << "a wire naming a missing column must be refused";
    } catch (const std::exception& e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("not_a_column"), std::string::npos);
        EXPECT_NE(what.find("GreedyComponent"), std::string::npos);
    }
}

/// An empty wire is a build-time mistake, not a run-time state — including
/// the case where the contract is non-empty but this pass selects nothing
/// from it (a run whose only declarations are reductions has no refresh).
TEST(AtomPack, MakeWirePlanRejectsPassThatSelectsNothing) {
    cpu::Frame frame(4);
    const GhostContract empty;
    EXPECT_THROW((void)cpu::comm::make_wire_plan(
                     frame, cpu::comm::PackKind::Comm, empty),
                 std::exception);

    constexpr std::array reductions_only = {
        GhostField::reduce_to_owner("fx", ColDType::Acc, 1, "test"),
    };
    GhostContract c;
    c.declare(reductions_only);
    EXPECT_THROW(
        (void)cpu::comm::make_wire_plan(frame, cpu::comm::PackKind::Comm, c),
        std::exception);
}

/// The reverse wire is the three force accumulators, so one row is three
/// `AccReal` and `reverse_payload_bytes` is linear in the row count.
TEST(AtomPack, MakeWirePlanOfEngineReverseWireIsThreeAccumulators) {
    cpu::Frame f = forces_frame(4);
    const cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Reverse, reverse_contract());

    EXPECT_EQ(plan.fields.size(), 3u);
    EXPECT_EQ(plan.row_bytes(), 3 * sizeof(AccReal));
    EXPECT_EQ(plan.bytes(0), 0u);
    EXPECT_EQ(plan.bytes(4), 4 * 3 * sizeof(AccReal));
}

/// Extra-field packer payload is `n_atoms * nsize` doubles:
/// `CommBrick::forward_comm(Packer&)` must Irecv that many bytes. nsize=1
/// (ChargePacker) hid a `n_recv` not `n_recv * nsize` post; RATTLE/SETTLE
/// use nsize=3.
TEST(AtomPack, PackerBytesIsAtomsTimesDoublesPerAtom) {
    EXPECT_EQ(cpu::comm::packer_bytes(7, 1), 7u * sizeof(double));
    EXPECT_EQ(cpu::comm::packer_bytes(5, 3), 15u * sizeof(double));
    EXPECT_EQ(cpu::comm::packer_bytes(0, 3), 0u);
}

/// A multi-component plugin column on the refresh wire makes the plan
/// non-canonical, so both ends take the row-major arm. The round trip must
/// preserve every value, including the PBC shift on the coordinate columns
/// and NO shift on the plugin column.
TEST(PackPlan, UnpackRestoresMultiComponentCommColumn) {
    cpu::Frame f = frame_with_comm_aux(6);
    cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Comm,
        wire_with("aux", ColDType::Storage, 2, cpu::comm::PackKind::Comm));
    // The plugin column is present, so this is NOT the canonical x/y/z plan.
    ASSERT_GT(plan.fields.size(), 3u);

    const int send[2] = {1, 2};
    const std::size_t bytes = plan.bytes(2);
    std::vector<std::byte> wire(bytes);
    const double shift[3] = {5.0, 0.0, 0.0};
    plan.pack(f, send, 2, shift, wire.data(), bytes);

    // Unpack into rows 4-5, which currently hold their own distinct values.
    plan.unpack(f, 2, /*first=*/4, wire.data(), bytes);

    for (int k = 0; k < 2; ++k) {
        SCOPED_TRACE("row " + std::to_string(k));
        const int src = send[k];
        const int dst = 4 + k;
        // Coordinates carry the image shift on x only.
        EXPECT_DOUBLE_EQ(f.span(kAtom_x)[dst],
                         static_cast<StorageReal>(src) + shift[0]);
        EXPECT_DOUBLE_EQ(f.span(kAtom_y)[dst],
                         static_cast<StorageReal>(10 * src));
        EXPECT_DOUBLE_EQ(f.span(kAtom_z)[dst],
                         static_cast<StorageReal>(100 * src));
        // The plugin column travels verbatim — both components, no shift.
        EXPECT_DOUBLE_EQ(f.span(kAux)(dst, 0),
                         static_cast<StorageReal>(1000 + src));
        EXPECT_DOUBLE_EQ(f.span(kAux)(dst, 1),
                         static_cast<StorageReal>(-2000 - src));
    }
}

/// A plugin column on the reverse wire routes the reverse codec down its
/// generic arm; the accumulate side must still be `+=` on every component.
TEST(PackPlan, AccumulateFoldsPluginAccumulator) {
    cpu::Frame f(6);
    f.block("atoms").insert("aux_acc",
                            cpu::ColumnSpec{ColDType::Acc, 2, ColGroup::Core, 0,
                                            kColMigrate | kColExchange,
                                            kDynamicFieldId});
    for (int i = 0; i < 6; ++i) {
        f.span(kAtom_fx)[i] = static_cast<AccReal>(i);
        f.span(kAtom_fy)[i] = static_cast<AccReal>(0);
        f.span(kAtom_fz)[i] = static_cast<AccReal>(0);
        f.span(kAuxAcc)(i, 0) = static_cast<AccReal>(7 * i);
        f.span(kAuxAcc)(i, 1) = static_cast<AccReal>(-3 * i);
    }
    cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Reverse,
        wire_with("aux_acc", ColDType::Acc, 2, cpu::comm::PackKind::Reverse));
    ASSERT_GT(plan.fields.size(), 3u);

    std::vector<std::byte> wire;
    plan.pack_rows(/*first=*/4, /*count=*/2, wire);
    ASSERT_EQ(wire.size(), plan.bytes(2));

    // Zero the owners so the fold is readable, then fold rows 4,5 onto 0,1.
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_fx)[i] = 0.0;
        f.span(kAuxAcc)(i, 0) = 0.0;
        f.span(kAuxAcc)(i, 1) = 0.0;
    }
    plan.accumulate(std::vector<int>{0, 1}, wire);

    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 4.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 5.0);
    EXPECT_DOUBLE_EQ(f.span(kAuxAcc)(0, 0), 7.0 * 4);
    EXPECT_DOUBLE_EQ(f.span(kAuxAcc)(0, 1), -3.0 * 4);
    EXPECT_DOUBLE_EQ(f.span(kAuxAcc)(1, 0), 7.0 * 5);
    EXPECT_DOUBLE_EQ(f.span(kAuxAcc)(1, 1), -3.0 * 5);
}

TEST(PackPlan, UnpackRestoresAllScalarBorderRows) {
    cpu::Frame f(6);
    for (int i = 0; i < 6; ++i) {
        f.span(kAtom_x)[i] = static_cast<StorageReal>(i);
        f.span(kAtom_y)[i] = static_cast<StorageReal>(10 * i);
        f.span(kAtom_z)[i] = static_cast<StorageReal>(100 * i);
        f.span(kAtom_tag)[i] = static_cast<TagInt>(500 + i);
        f.span(kAtom_type)[i] = i;
    }
    // The engine fields plus the force-field type a per-type style declares.
    ATV::GhostContract contract = ATV::base_fields::engine_contract();
    constexpr std::array typed = {
        ATV::GhostField::read_stable(kAtom_type, "test"),
    };
    contract.declare(typed);
    cpu::comm::PackPlan plan =
        cpu::comm::make_wire_plan(f, cpu::comm::PackKind::Border, contract);
    const int send[2] = {1, 3};
    const std::size_t bytes = plan.bytes(2);
    std::vector<std::byte> wire(bytes);
    const double shift[3] = {5.0, 0.0, 0.0};
    plan.pack(f, send, 2, shift, wire.data(), bytes);
    plan.unpack(f, 2, /*first=*/4, wire.data(), bytes);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[4], 1.0 + shift[0]);
    EXPECT_DOUBLE_EQ(f.span(kAtom_y)[4], 10.0);
    EXPECT_EQ(f.span(kAtom_tag)[4], static_cast<TagInt>(501));
    EXPECT_EQ(f.span(kAtom_type)[5], 3);
}

TEST(PackPlan, PackGathersEverySendIndex) {
    cpu::Frame f(8);
    for (int i = 0; i < 5; ++i) {
        f.span(kAtom_x)[i] = static_cast<StorageReal>(i);
        f.span(kAtom_tag)[i] = static_cast<TagInt>(500 + i);
    }
    // The endpoints look contiguous, but the interior row is elsewhere.
    const int send[] = {0, 4, 2};
    const double shift[] = {5.0, 0.0, 0.0};
    for (const auto kind :
         {cpu::comm::PackKind::Comm, cpu::comm::PackKind::Border}) {
        const auto plan =
            cpu::comm::make_wire_plan(f, kind, base_fields::engine_contract());
        std::vector<std::byte> wire(plan.bytes(3));
        plan.pack(f, send, 3, shift, wire.data(), wire.size());
        plan.unpack(f, 3, 5, wire.data(), wire.size());
        for (int k = 0; k < 3; ++k) {
            EXPECT_DOUBLE_EQ(f.span(kAtom_x)[5 + k], send[k] + shift[0]);
            if (kind == cpu::comm::PackKind::Border)
                EXPECT_EQ(f.span(kAtom_tag)[5 + k], 500 + send[k]);
        }
    }
}

TEST(PackPlan, PackRejectsSendIndexOutsideFrame) {
    cpu::Frame f(8);
    const double shift[] = {5.0, 0.0, 0.0};
    for (const auto kind :
         {cpu::comm::PackKind::Comm, cpu::comm::PackKind::Border}) {
        const auto plan =
            cpu::comm::make_wire_plan(f, kind, base_fields::engine_contract());
        std::vector<std::byte> wire(plan.bytes(3));
        const int invalid[] = {0, f.capacity(), 2};
        EXPECT_THROW(plan.pack(f, invalid, 3, shift, wire.data(), wire.size()),
                     std::out_of_range);
    }
}

/// A 3-component `image` on the border wire forces the row-major arm.
/// Round-tripping pins that layout against the scalar field-major arm.
TEST(PackPlan, UnpackRestoresBorderImageTriple) {
    cpu::Frame f(6);
    for (int i = 0; i < 6; ++i) {
        f.span(kAtom_x)[i] = static_cast<StorageReal>(i);
        f.span(kAtom_tag)[i] = static_cast<TagInt>(500 + i);
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_charge)[i] = static_cast<StorageReal>(0.25 * i);
        f.span(kAtom_image)(i, 0) = static_cast<ATV::ImageInt>(i);
        f.span(kAtom_image)(i, 1) = static_cast<ATV::ImageInt>(-i);
        f.span(kAtom_image)(i, 2) = static_cast<ATV::ImageInt>(2 * i);
    }
    cpu::comm::PackPlan plan =
        cpu::comm::make_wire_plan(f, cpu::comm::PackKind::Border, [] {
            // Everything this test asserts survives the round trip, plus
            // `image` — the three-component column that makes the border
            // wire row-major.
            ATV::GhostContract b;
            b.declare(ATV::base_fields::kEngine);
            constexpr std::array plugin = {
                ATV::GhostField::read_stable(kAtom_type, "test"),
                ATV::GhostField::read_stable(kAtom_charge, "test"),
                ATV::GhostField::read_stable("image", ColDType::Image, 3,
                                             "test"),
            };
            b.declare(plugin);
            return b;
        }());

    const int send[2] = {1, 3};
    const std::size_t bytes = plan.bytes(2);
    std::vector<std::byte> wire(bytes);
    const double no_shift[3] = {0.0, 0.0, 0.0};
    plan.pack(f, send, 2, no_shift, wire.data(), bytes);
    plan.unpack(f, 2, /*first=*/4, wire.data(), bytes);

    for (int k = 0; k < 2; ++k) {
        SCOPED_TRACE("row " + std::to_string(k));
        const int src = send[k];
        const int dst = 4 + k;
        EXPECT_EQ(f.span(kAtom_tag)[dst], static_cast<TagInt>(500 + src));
        EXPECT_EQ(f.span(kAtom_type)[dst], src);
        EXPECT_DOUBLE_EQ(f.span(kAtom_charge)[dst],
                         static_cast<StorageReal>(0.25 * src));
        // All three image components survive — the reason border is row-major.
        EXPECT_EQ(f.span(kAtom_image)(dst, 0), static_cast<ATV::ImageInt>(src));
        EXPECT_EQ(f.span(kAtom_image)(dst, 1),
                  static_cast<ATV::ImageInt>(-src));
        EXPECT_EQ(f.span(kAtom_image)(dst, 2),
                  static_cast<ATV::ImageInt>(2 * src));
    }
}

/// A scalar Storage plugin column whose `wire_id` is *numerically* `x` (0)
/// must still travel unshifted: PBC displacement is `kColPbcShift`, not
/// `wire_id <= z`. The old comparison would have added a box length here.
TEST(PackPlan, PackShiftsOnlyPbcFlaggedColumns) {
    cpu::Frame f(4);
    f.block("atoms").insert("qaux", cpu::ColumnSpec{ColDType::Storage, 1,
                                                    ColGroup::Core, 0,
                                                    kColMigrate | kColExchange,
                                                    /*wire_id=*/0});
    const ColKey<StorageReal> kQaux{"atoms", "qaux", /*wire_id=*/0,
                                    ColDType::Storage};
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_x)[i] = static_cast<StorageReal>(i);
        f.span(kAtom_y)[i] = static_cast<StorageReal>(0);
        f.span(kAtom_z)[i] = static_cast<StorageReal>(0);
        f.span(kQaux)[i] = static_cast<StorageReal>(40 + i);
    }
    cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Comm,
        wire_with("qaux", ColDType::Storage, 1, cpu::comm::PackKind::Comm));

    const int send[1] = {1};
    const std::size_t bytes = plan.bytes(1);
    std::vector<std::byte> wire(bytes);
    const double shift[3] = {5.0, 0.0, 0.0};
    plan.pack(f, send, 1, shift, wire.data(), bytes);
    plan.unpack(f, 1, /*first=*/3, wire.data(), bytes);

    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[3], static_cast<StorageReal>(1 + 5));
    EXPECT_DOUBLE_EQ(f.span(kQaux)[3], static_cast<StorageReal>(41));
}

/// The contract's cost model in one assertion. A `step`-freshness read is
/// what a style like DPD uses to get a current neighbour velocity, and the
/// wire it compiles onto must not degrade because it grew past x/y/z: any
/// number of SCALAR columns stays field-major, one sequential stream each. Pinned as a byte layout, not a round trip — a
/// round trip passes under either arm, which is how the two sides drifted
/// apart before.
TEST(PackPlan, PackLaysScalarCommColumnsOutFieldMajor) {
    cpu::Frame f(4);
    f.block("atoms").insert(
        "vaux", cpu::ColumnSpec{ColDType::Storage, 1, ColGroup::Core, 0,
                                kColMigrate | kColExchange, kDynamicFieldId});
    const ColKey<StorageReal> kVaux{"atoms", "vaux", kDynamicFieldId,
                                    ColDType::Storage};
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_x)[i] = static_cast<StorageReal>(i);
        f.span(kAtom_y)[i] = static_cast<StorageReal>(10 + i);
        f.span(kAtom_z)[i] = static_cast<StorageReal>(20 + i);
        f.span(kVaux)[i] = static_cast<StorageReal>(70 + i);
    }
    cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Comm,
        wire_with("vaux", ColDType::Storage, 1, cpu::comm::PackKind::Comm));
    ASSERT_EQ(plan.fields.size(), 4u);

    const int send[2] = {1, 2};
    const std::size_t bytes = plan.bytes(2);
    std::vector<std::byte> wire(bytes);
    const double no_shift[3] = {0.0, 0.0, 0.0};
    plan.pack(f, send, 2, no_shift, wire.data(), bytes);

    std::vector<StorageReal> got(8);
    std::memcpy(got.data(), wire.data(), bytes);
    // Field-major: all x, then all y, then all z, then all vaux — NOT
    // {x,y,z,vaux} per row.
    EXPECT_EQ(got, (std::vector<StorageReal>{1, 2, 11, 12, 21, 22, 71, 72}));

    plan.unpack(f, 2, /*first=*/2, wire.data(), bytes);
    EXPECT_DOUBLE_EQ(f.span(kVaux)[2], static_cast<StorageReal>(71));
    EXPECT_DOUBLE_EQ(f.span(kAtom_z)[3], static_cast<StorageReal>(22));
}

/// A plan compiled from a const Frame cannot be unpacked into, and that is
/// refused up front rather than by routing to a different layout. The
/// asymmetric `&& plan.writable` term that used to live inside the fast-path
/// condition is what made a conforming non-writable plan pack field-major and
/// unpack row-major.
TEST(PackPlan, UnpackRejectsPlanOfConstFrame) {
    cpu::Frame f(4);
    const cpu::Frame& cf = f;
    const ATV::GhostContract fwd = ATV::base_fields::engine_contract();
    const cpu::comm::PackPlan ro =
        cpu::comm::make_wire_plan(cf, cpu::comm::PackKind::Comm, fwd);
    ASSERT_FALSE(ro.writable);

    const std::size_t bytes = ro.bytes(1);
    std::vector<std::byte> wire(bytes);
    EXPECT_THROW(ro.unpack(f, 1, 0, wire.data(), bytes), std::exception);
}

/// A registry extension column flagged kColExchange travels with the row on
/// the exchange wire (sender and receiver share the extras layout, SPMD).
TEST(PackPlan, UnpackRowRestoresExchangedExtensionColumn) {
    cpu::Frame a(2);
    const ColKey<StorageReal> rho_key{"atoms", "rho", kDynamicFieldId,
                                      ColDType::Storage};
    const cpu::ColumnSpec rho_spec{
        ColDType::Storage, 2, ColGroup::Core, 0, kColMigrate | kColExchange,
        kDynamicFieldId};
    a.block("atoms").insert("rho", rho_spec);
    auto rho = a.span(rho_key);
    rho(1, 0) = 3.5;
    rho(1, 1) = 4.5;
    a.span(ATV::kAtom_x)[1] = 9.0;

    cpu::Frame b(2); // same extras layout on the receiving side (SPMD)
    b.block("atoms").insert("rho", rho_spec);

    auto send_plan = cpu::comm::make_exchange_plan(a);
    auto recv_plan = cpu::comm::make_exchange_plan(b);
    std::vector<std::byte> buf(send_plan.max_row_bytes());
    const auto packed = send_plan.pack_row(a, 1, buf.data(), buf.size());
    const auto unpacked = recv_plan.unpack_row(b, 0, buf.data(), packed);
    EXPECT_EQ(packed, unpacked);
    EXPECT_LE(packed, buf.size());

    EXPECT_EQ(b.span(ATV::kAtom_x)[0], StorageReal(9.0));
    auto rho_b = b.span(rho_key);
    EXPECT_EQ(rho_b(0, 0), StorageReal(3.5));
    EXPECT_EQ(rho_b(0, 1), StorageReal(4.5));
}

/// Pack a contiguous ghost run, fold it onto a disjoint set of owner rows,
/// and the owners must end up holding exactly what the ghosts carried.
///
/// This is the property the transport depends on and the one nothing could
/// check while the codec was file-scoped.
TEST(PackPlan, AccumulateRecoversPackedGhostForces) {
    // Rows 0-2 are owners (zeroed), rows 3-5 are the "ghosts" to fold back.
    cpu::Frame f = forces_frame(6);
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_fx)[i] = 0.0;
        f.span(kAtom_fy)[i] = 0.0;
        f.span(kAtom_fz)[i] = 0.0;
    }
    cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Reverse, reverse_contract());

    std::vector<std::byte> wire;
    plan.pack_rows(/*first=*/3, /*count=*/3, wire);
    ASSERT_EQ(wire.size(), plan.bytes(3));

    // Ghost 3 belongs to owner 0, ghost 4 to owner 1, ghost 5 to owner 2.
    const std::vector<int> owners{0, 1, 2};
    plan.accumulate(owners, wire);

    for (int i = 0; i < 3; ++i) {
        SCOPED_TRACE("owner " + std::to_string(i));
        const AccReal src = static_cast<AccReal>(i + 4); // ghost row i+3
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[i], src);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[i], 10.0 * src);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fz)[i], 100.0 * src);
    }
}

/// Accumulation is `+=`, not `=`. One owner can receive from several ghosts
/// — different swaps, different periodic images — and every contribution has
/// to survive. Folding the same payload twice must double the result.
TEST(PackPlan, AccumulateAddsRatherThanOverwrites) {
    cpu::Frame f = forces_frame(4);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_fx)[i] = 0.0;
        f.span(kAtom_fy)[i] = 0.0;
        f.span(kAtom_fz)[i] = 0.0;
    }
    cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Reverse, reverse_contract());

    std::vector<std::byte> wire;
    plan.pack_rows(/*first=*/2, /*count=*/2, wire);

    const std::vector<int> owners{0, 1};
    plan.accumulate(owners, wire);
    plan.accumulate(owners, wire);

    // Ghost row 2 carries 3, row 3 carries 4; folded twice.
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 2.0 * 3.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 2.0 * 4.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fz)[1], 2.0 * 400.0);
}

/// Several ghosts of the SAME owner fold onto that one row — the multi-hop
/// case, where a row can be a ghost of one rank at two periodic images.
TEST(PackPlan, AccumulateFoldsRepeatedOwnerRows) {
    cpu::Frame f = forces_frame(4);
    f.span(kAtom_fx)[0] = 0.0;
    f.span(kAtom_fy)[0] = 0.0;
    f.span(kAtom_fz)[0] = 0.0;
    cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Reverse, reverse_contract());

    std::vector<std::byte> wire;
    plan.pack_rows(/*first=*/1, /*count=*/3, wire);

    plan.accumulate(std::vector<int>{0, 0, 0}, wire);

    // Ghost rows 1, 2, 3 carry fx = 2, 3, 4.
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 2.0 + 3.0 + 4.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 10.0 * (2.0 + 3.0 + 4.0));
}

/// A swap that received nothing packs nothing.
TEST(PackPlan, PackRowsOfZeroRowsWritesNothing) {
    cpu::Frame f = forces_frame(3);
    cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Reverse, reverse_contract());

    std::vector<std::byte> wire;
    plan.pack_rows(/*first=*/0, /*count=*/0, wire);
    EXPECT_TRUE(wire.empty());
}

/// An empty payload folds nothing and touches no owner.
TEST(PackPlan, AccumulateOfEmptyPayloadLeavesOwners) {
    cpu::Frame f = forces_frame(3);
    cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Reverse, reverse_contract());

    const std::vector<std::byte> wire;
    plan.accumulate(std::vector<int>{}, wire);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 1.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 3.0);
}

/// A row count that disagrees with the payload is a wire-protocol error and
/// must throw rather than read past the buffer.
TEST(PackPlan, AccumulateRejectsRowCountMismatch) {
    cpu::Frame f = forces_frame(4);
    cpu::comm::PackPlan plan = cpu::comm::make_wire_plan(
        f, cpu::comm::PackKind::Reverse, reverse_contract());

    std::vector<std::byte> wire;
    plan.pack_rows(/*first=*/0, /*count=*/2, wire);

    // Three owner rows against a two-row payload.
    EXPECT_THROW(plan.accumulate(std::vector<int>{0, 1, 2}, wire),
                 std::exception);
}
