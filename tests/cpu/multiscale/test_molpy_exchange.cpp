/// @file tests/cpu/multiscale/test_molpy_exchange.cpp
/// @brief Unit tests of the molpy boundary of a solid
///        (cpu/multiscale/molpy_exchange.h). The C++ bridge writes one value
///        per row only; wider ties are covered from Python
///        (python/tests/test_multiscale.py).

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/multiscale/molpy_exchange.h"

using namespace ATV;

namespace {

void set(molrs::FrameRef& frame, const char* block, const char* key,
         std::vector<double> values) {
    molrs::frame_set_column_f64(frame, block, key,
                                {values.data(), values.size()});
}

void set_tied_nodes(molrs::FrameRef& frame, std::vector<std::uint64_t> values) {
    molrs::frame_set_column_u64(frame, "ties", "nodes",
                                {values.data(), values.size()});
}

/// Two nodes that move along x, and two atoms tied to one node each.
rust::Box<molrs::FrameRef> solid() {
    auto frame = molrs::frame_new();
    set(*frame, "nodes", "x", {1, 2});
    set(*frame, "nodes", "y", {3, 4});
    set(*frame, "nodes", "z", {5, 6});
    set(*frame, "nodes", "ux", {7, 8});
    set(*frame, "nodes", "ux_load", {9, 10});
    set(*frame, "nodes", "vx", {11, 12});
    const std::vector<std::int32_t> held{0, 1}, atom{6, 5};
    molrs::frame_set_column_i32(*frame, "nodes", "ux_held",
                                {held.data(), held.size()});
    const std::vector<std::uint64_t> element{0, 1};
    molrs::frame_set_column_u64(*frame, "elements", "nodes",
                                {element.data(), element.size()});
    molrs::frame_set_column_i32(*frame, "ties", "atom",
                                {atom.data(), atom.size()});
    set_tied_nodes(*frame, {1, 0});
    set(*frame, "ties", "weights", {1, 1});
    return frame;
}

} // namespace

TEST(SolidExchange, SolidFromMolpyReadsNodesAndTies) {
    const auto source = solid();
    const auto frame = cpu::solid_from_molpy(*source);
    const auto& ux = cpu::fem::Elasticity::kUnknowns[0];
    for (int n = 0; n < 2; ++n) {
        EXPECT_EQ(frame.span(ux.value)[n], 7 + n);
        EXPECT_EQ(frame.span(cpu::kNodeVelocity[0])[n], 11 + n);
        EXPECT_EQ(frame.span(cpu::kNodeVelocity[1])[n], 0);
        EXPECT_EQ(frame.span(cpu::kNodeTieForce[0])[n], 0);
        EXPECT_EQ(frame.span(cpu::kTieAtom)[n], 6 - n);
        EXPECT_EQ(frame.span(cpu::kTieNodes)(n, 0), 1 - n);
        EXPECT_EQ(frame.span(cpu::kTieWeights)(n, 0), 1);
    }
    // A direction without a displacement is rigid.
    EXPECT_FALSE(
        frame.has("nodes", cpu::fem::Elasticity::kUnknowns[1].value.key));
}

TEST(SolidExchange, SolidFromMolpyRejectsUnusableInput) {
    const auto empty = molrs::frame_new();
    EXPECT_THROW(cpu::solid_from_molpy(*empty), std::invalid_argument);
    auto beyond = solid();
    set_tied_nodes(*beyond, {0, std::uint64_t{1} << 32});
    EXPECT_THROW(cpu::solid_from_molpy(*beyond), std::invalid_argument);
}

TEST(SolidExchange, SolidToMolpyWritesTheMotion) {
    auto target = solid();
    auto frame = cpu::solid_from_molpy(*target);
    frame.span(cpu::fem::Elasticity::kUnknowns[0].value)[1] = 20;
    frame.span(cpu::kNodeVelocity[0])[0] = 21;
    frame.span(cpu::kNodeTieForce[2])[1] = 22;
    frame.span(cpu::fem::kNodePosition[1])[0] = 23;
    cpu::solid_to_molpy(frame, *target);
    EXPECT_EQ(molrs::frame_column_f64(*target, "nodes", "ux")[1], 20);
    EXPECT_EQ(molrs::frame_column_f64(*target, "nodes", "vx")[0], 21);
    EXPECT_EQ(molrs::frame_column_f64(*target, "nodes", "fz")[1], 22);
    EXPECT_EQ(molrs::frame_column_f64(*target, "nodes", "y")[0], 23);
    EXPECT_EQ(molrs::frame_column_f64(*target, "nodes", "ux_load")[1], 10);
}

TEST(SolidExchange, SolidBlocksPassTheAtomsOnlyWhenNamed) {
    auto source = solid();
    for (const char* axis : {"x", "y", "z"})
        set(*source, "atoms", axis, {0});
    molrs::KeyedMetaValue units{};
    units.key = "units_style";
    units.dtype = molrs::MetaType::String;
    units.string_value = "lj";
    molrs::frame_set_meta(*source, units);
    EXPECT_THROW(cpu::from_molpy_for_run(*source, "lj"), std::runtime_error);
    EXPECT_EQ(
        cpu::from_molpy_for_run(*source, "lj", cpu::kSolidBlocks).nlocal(), 1);
}
