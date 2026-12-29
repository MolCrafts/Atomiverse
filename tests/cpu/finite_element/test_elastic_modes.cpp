/// @file tests/cpu/finite_element/test_elastic_modes.cpp
/// @brief Validation and the single free equation of a spring.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/elastic_modes.h"
#include "mesh_helpers.h"

using namespace ATV::cpu::fem;

TEST(ElasticModes, ConstructorRejectsInvalidDensity)
{
    for (double density :
         {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(ElasticModes{density}, std::invalid_argument);
}

TEST(ElasticModes, SetElementRejectsNull) { EXPECT_THROW(ElasticModes(1).set_element(nullptr), std::invalid_argument); }

TEST(ElasticModes, SetWeakFormRequiresElasticMaterial)
{
    ElasticModes problem(1);
    EXPECT_THROW(problem.set_weak_form(nullptr), std::invalid_argument);
    EXPECT_THROW(problem.set_weak_form(std::make_shared<Conduction>(1)), std::invalid_argument);
}

TEST(ElasticModes, RunRequiresBothParts)
{
    ElasticModes problem(1);
    const ATV::cpu::Frame frame;
    EXPECT_THROW((void)problem.run(frame), std::logic_error);
    problem.set_element(std::make_shared<LinearSegment>());
    EXPECT_THROW((void)problem.run(frame), std::logic_error);
}

TEST(ElasticModes, RunRejectsIncompatibleDimensions)
{
    ElasticModes problem(1);
    const ATV::cpu::Frame frame;
    problem.set_element(std::make_shared<LinearSegment>());
    problem.set_weak_form(std::make_shared<Elasticity>(10, 0.25));
    EXPECT_THROW((void)problem.run(frame), std::invalid_argument);
    problem.set_element(std::make_shared<LinearTetrahedron>());
    problem.set_weak_form(std::make_shared<AxialBar>(10));
    EXPECT_THROW((void)problem.run(frame), std::invalid_argument);
}

TEST(ElasticModes, RunRejectsFullyHeldMesh)
{
    ElasticModes problem(1);
    auto element = std::make_shared<LinearTetrahedron>();
    problem.set_element(element);
    problem.set_weak_form(std::make_shared<Elasticity>(10, 0.25));
    auto frame = fem_test::cube(*element, problem.unknowns(), 1);
    for (const auto& field : problem.unknowns())
    {
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
            frame.span(field.held)[n] = 1;
    }
    EXPECT_THROW((void)problem.run(frame), std::invalid_argument);
}

TEST(ElasticModes, RunUsesHalfTheSegmentMassAtTheFreeEnd)
{
    using namespace ATV;
    cpu::Frame frame;
    auto& nodes = frame.blocks.emplace("nodes", cpu::Block(2)).first->second;
    for (const auto& axis : kNodePosition)
        nodes.insert(axis.key, {.dtype = ColDType::Acc});
    const auto& ux = AxialBar::kUnknowns[0];
    nodes.insert(ux.value.key, {.dtype = ColDType::Acc});
    nodes.insert(ux.load.key, {.dtype = ColDType::Acc});
    nodes.insert(ux.held.key, {.dtype = ColDType::Int});
    frame.blocks.emplace("elements", cpu::Block(1));
    frame.block("elements").insert(kElementNodes.key, {.dtype = ColDType::Int, .cols = 2});
    frame.span(kElementNodes)(0, 1) = 1;
    frame.span(kNodePosition[0])[1] = 2;
    frame.span(ux.held)[0] = 1;

    // Hooke's law with k = EA/h = 18 N/m and tip mass ρh/2 = 2 kg gives ω² = 9 s⁻².
    ElasticModes problem(2);
    problem.set_element(std::make_shared<LinearSegment>());
    problem.set_weak_form(std::make_shared<AxialBar>(36));
    const auto [omega, modes] = problem.run(frame);
    ASSERT_EQ(omega.size(), 1U);
    ASSERT_EQ(modes.size(), 2U);
    EXPECT_NEAR(omega[0], 3, 1e-14);
    EXPECT_EQ(modes[0], 0);
    EXPECT_NEAR(std::abs(modes[1]), std::sqrt(0.5), 1e-14);
}
