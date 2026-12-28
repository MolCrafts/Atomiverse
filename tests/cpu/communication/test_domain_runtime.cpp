/// @file tests/cpu/communication/test_domain_runtime.cpp
/// @brief Unit tests of `cpu::communication::DomainRuntime`
///        (cpu/communication/domain_runtime.h): `allocate` publishes the
///        decomposition and the sole communicator, and `bind_frame` sets up
///        the single-rank partition and decides who keeps the tag maps.
///
/// `DomainRuntime` frees the tag→row map when nothing resolves global tags at
/// run time (~50 B/atom, twice). The predicate used to be
/// `!frame.has_bonded()`, which asks the wrong question: a component can name
/// atoms by tag and carry no topology at all (`FixSettle` is handed water
/// triples as tags and has no bonds). The need is now declared
/// (`Component::requires_tag_index`) and handed to `bind_frame`; the
/// driver-side scan that feeds it is tested with `Driver`.

#include <gtest/gtest.h>

#include <cstdint>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/communication/domain_runtime.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace
{

/// Two tagged atoms without bonded topology, tag index already built.
cpu::Frame two_atoms()
{
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = 1.0 * i;
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = 0.0;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(10.0);
    f.rebuild_tag_index(0, 2);
    return f;
}

cpu::Frame make_small_frame(int n)
{
    cpu::Frame frame(n);
    frame.box = ATV::cpu::Box::cubic(10.0);
    for (int i = 0; i < n; ++i)
    {
        frame.span(ATV::kAtom_x)[i] = 0.1 * i;
        frame.span(ATV::kAtom_y)[i] = 0.2 * i;
        frame.span(ATV::kAtom_z)[i] = 0.3 * i;
        frame.span(ATV::kAtom_mass)[i] = 1.0;
    }
    return frame;
}

} // namespace

// ── allocate ─────────────────────────────────────────────────────────────

/// The decomposition and the communicator are published on the context even
/// on a single rank (serial CommBrick methods no-op).
TEST(DomainRuntime, AllocatePublishesDecompositionAndComm)
{
    cpu::Context ctx;
    cpu::communication::DomainRuntime domain;
    domain.allocate(ctx);
    ASSERT_NE(ctx.md.dd, nullptr);
    EXPECT_EQ(ctx.md.dd, domain.dd());
    ASSERT_NE(ctx.md.comm, nullptr);
    EXPECT_EQ(ctx.md.comm, domain.comm());
}

// ── bind_frame ───────────────────────────────────────────────────────────

/// Single rank: identity topology, every row owned, no ghosts.
TEST(DomainRuntime, BindFrameLeavesSingleRankIdentityPartition)
{
    auto frame = make_small_frame(64);
    cpu::Context ctx;
    cpu::communication::DomainRuntime domain;
    domain.allocate(ctx);
    domain.bind_frame(frame, ctx);

    ASSERT_NE(ctx.md.dd, nullptr);
    EXPECT_EQ(ctx.md.dd->dims[0], 1);
    EXPECT_EQ(ctx.md.dd->dims[1], 1);
    EXPECT_EQ(ctx.md.dd->dims[2], 1);
    EXPECT_EQ(ctx.md.dd->coords[0], 0);
    EXPECT_EQ(ctx.md.dd->coords[1], 0);
    EXPECT_EQ(ctx.md.dd->coords[2], 0);
    EXPECT_EQ(frame.nlocal(), 64);
    EXPECT_EQ(frame.nghost(), 0) << "a fresh binding has no ghost rows";
    EXPECT_EQ(frame.capacity(), frame.nlocal());
    EXPECT_EQ(ctx.md.dd->neighbor_generation, static_cast<std::uint64_t>(0));
}

/// A frame carrying bonded topology keeps an identity tag→local map.
TEST(DomainRuntime, BindFrameMapsTagsToRowsForBondedFrame)
{
    const int n = 48;
    auto frame = make_small_frame(n);
    // Give the frame bonded topology so the map is maintained.
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i + 1 < n; i += 2)
        frame.add_bond(i, i + 1, 0);
    cpu::Context ctx;
    cpu::communication::DomainRuntime domain;
    domain.allocate(ctx);
    domain.bind_frame(frame, ctx);

    ASSERT_NE(ctx.md.dd, nullptr);
    EXPECT_EQ(static_cast<int>(ctx.md.dd->tag_to_local.size()), n);
    for (int i = 0; i < n; ++i)
    {
        auto it = ctx.md.dd->tag_to_local.find(frame.span(ATV::kAtom_tag)[i]);
        ASSERT_NE(it, ctx.md.dd->tag_to_local.end())
            << "tag " << frame.span(ATV::kAtom_tag)[i] << " missing from tag_to_local";
        EXPECT_EQ(it->second, i);
    }
}

/// Nothing resolves tags (no bonds, nobody declared the need): both maps
/// are released, and the per-atom hash-node memory is never paid.
TEST(DomainRuntime, BindFrameReleasesTagMapsWhenNothingResolvesTags)
{
    cpu::Frame f = two_atoms();
    ASSERT_FALSE(f.has_bonded());
    ASSERT_EQ(f.meta.get(cpu::kTagIndex).size(), 2u);

    cpu::Context ctx;
    cpu::communication::DomainRuntime dr;
    dr.allocate(ctx);
    dr.bind_frame(f, ctx, /*tag_index_required=*/false);

    EXPECT_TRUE(f.meta.get(cpu::kTagIndex).empty()) << "the local tag index must be released without bonded topology";
    ASSERT_NE(ctx.md.dd, nullptr);
    EXPECT_TRUE(ctx.md.dd->tag_to_local.empty()) << "tag_to_local must not be populated for a frame without "
                                                    "bonded topology";
}

TEST(DomainRuntime, BindFrameKeepsTagIndexWhenRequired)
{
    cpu::Frame f = two_atoms();
    ASSERT_FALSE(f.has_bonded()); // the old predicate would drop it here

    cpu::Context ctx;
    cpu::communication::DomainRuntime dr;
    dr.allocate(ctx);
    dr.bind_frame(f, ctx, /*tag_index_required=*/true);

    const auto& index = f.meta.get(cpu::kTagIndex);
    ASSERT_EQ(index.size(), 2u);
    EXPECT_EQ(index.at(f.span(kAtom_tag)[0]), 0);
    EXPECT_EQ(index.at(f.span(kAtom_tag)[1]), 1);
}
