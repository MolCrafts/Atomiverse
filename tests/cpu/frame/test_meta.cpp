/// @file tests/cpu/frame/test_meta.cpp
/// @brief Unit tests of `cpu::MetaMap` (cpu/frame/meta.h): the typed meta
///        region of a Frame — get/set aliasing, owned entries, the absent-key
///        error, and stale `MetaRef` detection after an insert.

#include <gtest/gtest.h>

#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/meta.h"

using namespace ATV;

TEST(MetaMap, SetWritesTheValueGetReturns)
{
    cpu::Frame frame(5);
    frame.meta.get(ATV::kEnergy) = -1.25;
    EXPECT_EQ(frame.meta.get(kEnergy), -1.25);
    frame.meta.set(kEnergy, -2.5);
    EXPECT_EQ(frame.meta.get(ATV::kEnergy), -2.5);
}

TEST(MetaMap, InsertAddsOwnedEntry)
{
    cpu::Frame frame(1);
    constexpr MetaKey<std::string> note{"note", true};
    EXPECT_FALSE(frame.meta.contains(note.key));
    frame.meta.insert(note, std::string("equilibrated"));
    EXPECT_TRUE(frame.meta.contains(note.key));
    EXPECT_EQ(frame.meta.get(note), "equilibrated");
    EXPECT_TRUE(frame.meta.contains(kNLocal.key));
}

TEST(MetaMap, MergeMissingTransfersNodesAndInvalidatesBothMapsOnChange)
{
    cpu::MetaMap prepared;
    cpu::MetaMap destination;
    prepared.insert(kEnergy, 2.);
    destination.insert(kEnergy, 1.);
    prepared.insert(kDipole, {});
    auto src = prepared.ref(kDipole);
    auto dst = destination.ref(kEnergy);
    const auto* storage = src.data();
    destination.merge_missing(prepared);
    EXPECT_TRUE(src.stale());
    EXPECT_TRUE(dst.stale());
    EXPECT_EQ(&destination.get(kDipole), storage);
    EXPECT_FALSE(prepared.contains(kDipole.key));
    EXPECT_EQ(prepared.get(kEnergy), 2.);
    EXPECT_EQ(destination.get(kEnergy), 1.);
    dst = destination.ref(kEnergy);
    destination.merge_missing(prepared);
    EXPECT_FALSE(dst.stale());
}

TEST(MetaMap, GetRejectsAbsentKey)
{
    cpu::Frame frame(1);
    constexpr MetaKey<std::string> absent{"absent", true};
    EXPECT_THROW(frame.meta.get(absent), cpu::meta_error);
}

TEST(MetaMap, InsertInvalidatesOutstandingRefs)
{
    cpu::Frame frame(2);
    auto e = frame.meta.ref(kEnergy);
    e.get() = 1.25;
    EXPECT_FALSE(e.stale());
    constexpr MetaKey<double> kExtra{"test_extra_meta", true};
    frame.meta.insert(kExtra, 0.0);
    EXPECT_TRUE(e.stale());
    EXPECT_THROW((void)e.get(), cpu::stale_handle_error);
    auto e2 = frame.meta.ref(kEnergy);
    EXPECT_FALSE(e2.stale());
    EXPECT_EQ(e2.get(), 1.25);
}
