/// @file tests/cpu/finite_element/test_molpy_exchange.cpp
/// @brief Unit tests of the molpy boundary of a mesh
///        (cpu/finite_element/molpy_exchange.h). The C++ bridge writes columns
///        of one value per row only; elements of several nodes are covered
///        from Python (python/tests/test_fem.py).

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/finite_element/molpy_exchange.h"
#include "atomiverse/cpu/finite_element/rigid_plane.h"
#include "atomiverse/cpu/finite_element/weak_form.h"

using namespace ATV::cpu::fem;

namespace
{

void set(molrs::FrameRef& frame, const char* key, std::vector<double> values)
{
    molrs::frame_set_column_f64(frame, "nodes", key, {values.data(), values.size()});
}

void set_element_nodes(molrs::FrameRef& frame, std::vector<std::uint64_t> values)
{
    molrs::frame_set_column_u64(frame, "elements", "nodes", {values.data(), values.size()});
}

/// Two nodes and three one-node elements.
rust::Box<molrs::FrameRef> mesh()
{
    auto frame = molrs::frame_new();
    set(*frame, "x", {1, 2});
    set(*frame, "y", {3, 4});
    set(*frame, "z", {5, 6});
    set(*frame, "temperature", {7, 8});
    set(*frame, "temperature_load", {9, 10});
    const std::array<std::int32_t, 2> held{0, 1};
    molrs::frame_set_column_i32(*frame, "nodes", "temperature_held", {held.data(), held.size()});
    set_element_nodes(*frame, {1, 0, 1});
    return frame;
}

} // namespace

TEST(MolpyExchange, FromMolpyReadsMesh)
{
    const auto source = mesh();
    const auto frame = from_molpy(*source, Conduction::kUnknowns);
    const auto& [value, load, held] = Conduction::kUnknowns[0];
    for (int n = 0; n < 2; ++n)
    {
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(frame.span(kNodePosition[d])[n], 1 + 2 * d + n);
        EXPECT_EQ(frame.span(value)[n], 7 + n);
        EXPECT_EQ(frame.span(load)[n], 9 + n);
        EXPECT_EQ(frame.span(held)[n], n);
    }
    const auto nodes = frame.span(kElementNodes);
    ASSERT_EQ(frame.block("elements").rows(), 3);
    ASSERT_EQ(nodes.cols(), 1);
    EXPECT_EQ(nodes(0, 0), 1);
    EXPECT_EQ(nodes(1, 0), 0);
    EXPECT_EQ(nodes(2, 0), 1);
}

TEST(MolpyExchange, FromMolpyRejectsMissingBlock)
{
    auto source = molrs::frame_new();
    EXPECT_THROW(from_molpy(*source, Conduction::kUnknowns), std::invalid_argument);
    set(*source, "x", {0});
    EXPECT_THROW(from_molpy(*source, {}), std::invalid_argument);
}

TEST(MolpyExchange, FromMolpyRejectsMissingColumn)
{
    const auto source = mesh();
    EXPECT_ANY_THROW(from_molpy(*source, Elasticity::kUnknowns));
}

TEST(MolpyExchange, FromMolpyRejectsNodeBeyondInt)
{
    auto source = mesh();
    set_element_nodes(*source, {0, 1, std::uint64_t{1} << 32});
    EXPECT_THROW(from_molpy(*source, Conduction::kUnknowns), std::invalid_argument);
}

TEST(MolpyExchange, ToMolpyWritesValuesOnly)
{
    auto target = mesh();
    auto frame = from_molpy(*target, Conduction::kUnknowns);
    const auto& [value, load, held] = Conduction::kUnknowns[0];
    frame.span(value)[0] = -1;
    frame.span(load)[0] = -1;
    to_molpy(frame, *target, Conduction::kUnknowns);
    EXPECT_EQ(molrs::frame_column_f64(*target, "nodes", "temperature")[0], -1);
    EXPECT_EQ(molrs::frame_column_f64(*target, "nodes", "temperature")[1], 8);
    EXPECT_EQ(molrs::frame_column_f64(*target, "nodes", "temperature_load")[0], 9);
}

TEST(MolpyExchange, ToMolpyRejectsAnotherNumberOfNodes)
{
    const auto frame = from_molpy(*mesh(), Conduction::kUnknowns);
    auto target = molrs::frame_new();
    set(*target, "x", {0, 0, 0});
    EXPECT_THROW(to_molpy(frame, *target, Conduction::kUnknowns), std::invalid_argument);
}

TEST(MolpyExchange, FromMolpyRequiresSelectedContactMask)
{
    auto source = mesh();
    EXPECT_THROW(from_molpy(*source, {}, true), std::invalid_argument);
    const std::array<std::int32_t, 2> mask{1, 0};
    molrs::frame_set_column_i32(*source, "nodes", "contact_candidate", {mask.data(), mask.size()});
    const auto frame = from_molpy(*source, {}, true);
    EXPECT_EQ(frame.span(kContactCandidate)[0], 1);
    EXPECT_EQ(frame.span(kContactCandidate)[1], 0);
    EXPECT_FALSE(from_molpy(*source, {}).has("nodes", "contact_candidate"));
}

TEST(MolpyExchange, ToMolpyWritesSelectedContactResults)
{
    auto target = mesh();
    auto frame = from_molpy(*target, {});
    for (const auto& key : kContactResults)
    {
        frame.block("nodes").insert(key.key, {.dtype = key.dtype});
        frame.span(key)[0] = -3;
        frame.span(key)[1] = 4;
    }
    to_molpy(frame, *target, {}, true);
    for (const auto& key : kContactResults)
    {
        const auto values = molrs::frame_column_f64(*target, "nodes", key.key);
        EXPECT_EQ(values[0], -3);
        EXPECT_EQ(values[1], 4);
    }
}

TEST(MolpyExchange, FromMolpyReadsHeatFluxOnlyWithTemperature)
{
    auto source = mesh();
    const std::array<std::int32_t, 2> elements{1, 2};
    const std::array<std::int32_t, 2> faces{0, 3};
    const std::array<double, 2> flux{12, -12};
    molrs::frame_set_column_i32(*source, "heat_flux", "element_row", {elements.data(), elements.size()});
    EXPECT_THROW(from_molpy(*source, Conduction::kUnknowns), std::invalid_argument);
    EXPECT_FALSE(from_molpy(*source, {}).blocks.contains("heat_flux"));
    molrs::frame_set_column_i32(*source, "heat_flux", "face", {faces.data(), faces.size()});
    molrs::frame_set_column_f64(*source, "heat_flux", "flux", {flux.data(), flux.size()});
    const auto frame = from_molpy(*source, Conduction::kUnknowns);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_EQ(frame.span(kHeatElement)[i], elements[i]);
        EXPECT_EQ(frame.span(kHeatFace)[i], faces[i]);
        EXPECT_EQ(frame.span(kHeatFlux)[i], flux[i]);
    }
}
