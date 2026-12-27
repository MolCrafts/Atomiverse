/// @file tests/cuda/frame/test_molpy_exchange.cu
/// @brief Unit tests of cuda::from_molpy / cuda::to_molpy
///        (cuda/frame/molpy_exchange.cuh): round trip and field alignment.
///
/// Covers the rust-frame-lowering-04 acceptance criteria:
///   - ac-002: a cuda::Frame produced by cuda::from_molpy carries the
///             aligned field set -- per-atom charge / tag / image plus a
///             device-resident SystemScalars -- matching cpu::Frame.
///   - ac-003: molpy.Frame -> cuda::Frame -> molpy.Frame round-trips
///             positions / velocities / charge element-wise (explicit
///             H2D on from_molpy, explicit D2H on to_molpy).
///
/// The suite is `MolpyExchange`: the header declares free functions. A
/// missing required column is refused by cpu::from_molpy before any device
/// work; that is pinned by the CPU tests.

#include <array>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/frame/molpy_exchange.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/molpy.hpp"
#include "owned_order_helpers.h"

using namespace ATV;

namespace {

// Three atoms, one bond, a cubic box -- all per-atom result columns set.
::rust::Box<molrs::FrameRef> make_full_frame() {
    auto fr = molrs::frame_new();
    molrs::KeyedMetaValue unit_meta;
    unit_meta.key = "units_style";
    unit_meta.dtype = molrs::MetaType::String;
    unit_meta.string_value = "lj";
    molrs::frame_set_meta(*fr, std::move(unit_meta));

    const std::vector<double> x = {0.0, 1.5, 3.0};
    const std::vector<double> y = {0.1, 1.6, 3.1};
    const std::vector<double> z = {0.2, 1.7, 3.2};
    const std::vector<double> vx = {0.01, 0.02, 0.03};
    const std::vector<double> vy = {-0.01, -0.02, -0.03};
    const std::vector<double> vz = {0.04, 0.05, 0.06};
    const std::vector<double> mass = {12.011, 1.008, 15.999};
    const std::vector<double> charge = {-0.5, 0.25, 0.25};
    const std::vector<std::int32_t> type = {1, 2, 3};
    const std::vector<std::int32_t> tag = {10, 11, 12};

    molrs::frame_set_column_f64(
        *fr, "atoms", "x", ::rust::Slice<const double>(x.data(), x.size()));
    molrs::frame_set_column_f64(
        *fr, "atoms", "y", ::rust::Slice<const double>(y.data(), y.size()));
    molrs::frame_set_column_f64(
        *fr, "atoms", "z", ::rust::Slice<const double>(z.data(), z.size()));
    molrs::frame_set_column_f64(
        *fr, "atoms", "vx", ::rust::Slice<const double>(vx.data(), vx.size()));
    molrs::frame_set_column_f64(
        *fr, "atoms", "vy", ::rust::Slice<const double>(vy.data(), vy.size()));
    molrs::frame_set_column_f64(
        *fr, "atoms", "vz", ::rust::Slice<const double>(vz.data(), vz.size()));
    molrs::frame_set_column_f64(
        *fr, "atoms", "mass",
        ::rust::Slice<const double>(mass.data(), mass.size()));
    molrs::frame_set_column_f64(
        *fr, "atoms", "charge",
        ::rust::Slice<const double>(charge.data(), charge.size()));
    const std::vector<std::uint64_t> z_num(type.begin(), type.end());
    molrs::frame_set_column_u64(
        *fr, "atoms", "atomic_number",
        ::rust::Slice<const std::uint64_t>(z_num.data(), z_num.size()));
    molrs::frame_set_column_i32(
        *fr, "atoms", "tag",
        ::rust::Slice<const std::int32_t>(tag.data(), tag.size()));

    // molpy endpoints are zero-based rows into atoms, whose tags are 10, 11, 12.
    const std::vector<std::uint64_t> bi = {0}, bj = {1}, bt = {1};
    molrs::frame_set_column_u64(
        *fr, "bonds", "atomi",
        ::rust::Slice<const std::uint64_t>(bi.data(), bi.size()));
    molrs::frame_set_column_u64(
        *fr, "bonds", "atomj",
        ::rust::Slice<const std::uint64_t>(bj.data(), bj.size()));
    molrs::frame_set_column_u64(
        *fr, "bonds", "type_id",
        ::rust::Slice<const std::uint64_t>(bt.data(), bt.size()));

    const std::vector<double> h = {20.0, 0.0, 0.0, 0.0, 20.0,
                                   0.0,  0.0, 0.0, 20.0};
    molrs::frame_set_box(*fr, ::rust::Slice<const double>(h.data(), h.size()),
                         ::rust::Slice<const double>(
                             std::array<double, 3>{0.0, 0.0, 0.0}.data(), 3),
                         ::rust::Slice<const bool>(
                             std::array<bool, 3>{true, true, true}.data(), 3));
    return fr;
}

} // namespace

// ── ac-002: the materialized cuda::Frame carries the aligned field set ──

TEST(MolpyExchange, FromMolpyAllocatesAlignedFieldSet) {
    auto fr = make_full_frame();
    cuda::Frame d = cuda::from_molpy(*fr);

    EXPECT_EQ(d.n_atoms(), 3);
    EXPECT_EQ(d.n_bonds(), 1);

    // Per-atom arrays aligned with cpu::Frame: charge / tag / image present.
    EXPECT_NE(d.atoms.x, nullptr);
    EXPECT_NE(d.atoms.charge, nullptr);
    EXPECT_NE(d.atoms.tag, nullptr);
    EXPECT_NE(d.atoms.image, nullptr);
    // System scalars are a single device-resident SystemScalars struct.
    EXPECT_NE(d.scalars, nullptr);
    EXPECT_NE(d.box, nullptr);

    cuda::destroy(d);
}

// ── ac-003: molpy.Frame -> cuda::Frame -> to_molpy round-trips ────────

TEST(MolpyExchange, ToMolpyRoundTripsFromMolpyColumns) {
    auto fr = make_full_frame();

    const std::vector<double> x = {0.0, 1.5, 3.0};
    const std::vector<double> vy = {-0.01, -0.02, -0.03};
    const std::vector<double> charge = {-0.5, 0.25, 0.25};

    cuda::Frame d = cuda::from_molpy(*fr);
    ASSERT_EQ(d.n_atoms(), 3);

    // Explicit D2H write-back into the same molpy.Frame.
    cuda::to_molpy(d, *fr);

    auto rx = molrs::frame_column_f64(*fr, "atoms", "x");
    auto rvy = molrs::frame_column_f64(*fr, "atoms", "vy");
    auto rq = molrs::frame_column_f64(*fr, "atoms", "charge");
    ASSERT_EQ(rx.size(), 3u);
    ASSERT_EQ(rvy.size(), 3u);
    ASSERT_EQ(rq.size(), 3u);
    // cuda::Frame stores charges as force_t and velocities as mixed_t (FP32 in
    // single mode; positions round-trip through pos_t + correction), so the
    // H2D/D2H round trip is element-wise equal only to float precision.
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(rx[i], x[i], 1e-5);
        EXPECT_NEAR(rvy[i], vy[i], 1e-5);
        EXPECT_NEAR(rq[i], charge[i], 1e-5);
    }

    // System scalars cross the boundary as exact typed meta, never a synthetic
    // "scalars" block — mirrors tests/cpu/frame/test_molpy_exchange.cpp.
    EXPECT_FALSE(molrs::frame_has_block(*fr, "scalars"));

    cuda::destroy(d);
}

#ifdef ATV_HAS_NEIGHBOR
TEST(MolpyExchange, ToMolpyRestoresOwnedRowsBeforeWritingResults) {
    auto fr = make_full_frame();
    const std::uint64_t types[] = {2, 0, 1};
    molrs::frame_set_column_u64(*fr, "atoms", "type_id",
                                ::rust::Slice<const std::uint64_t>(types, 3));
    auto device = cuda::from_molpy(*fr);
    atv_test::cycle_owned_rows(device);
    cuda::to_molpy(device, *fr);
    cuda::destroy(device);

    const auto tags = molrs::frame_column_i32(*fr, "atoms", "tag");
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(tags[i], 10 + i);
        EXPECT_EQ(molrs::frame_column_u64(*fr, "atoms", "type_id")[i],
                  types[i]);
        EXPECT_EQ(molrs::frame_column_u64(*fr, "atoms", "atomic_number")[i],
                  i + 1);
        EXPECT_EQ(molrs::frame_column_f64(*fr, "atoms", "x")[i], 1.5 * i);
        EXPECT_EQ(molrs::frame_column_f64(*fr, "atoms", "fx")[i], i + 1);
        EXPECT_EQ(molrs::frame_column_i32(*fr, "atoms", "ix")[i], i + 4);
    }
    EXPECT_EQ(tags[molrs::frame_column_u64(*fr, "bonds", "atomi")[0]], 10);
    EXPECT_EQ(tags[molrs::frame_column_u64(*fr, "bonds", "atomj")[0]], 11);
    EXPECT_EQ(molrs::frame_column_u64(*fr, "bonds", "type_id")[0], 1);
}
#endif
