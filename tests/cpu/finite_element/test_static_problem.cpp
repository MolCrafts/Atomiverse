/// @file tests/cpu/finite_element/test_static_problem.cpp
/// @brief Unit tests of `StaticProblem` (cpu/finite_element/static_problem.h):
///        fields that every element represents exactly, held values, and
///        refused input.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/finite_element/static_problem.h"
#include "mesh_helpers.h"

using namespace ATV::cpu::fem;
using ATV::cpu::Frame;

namespace
{

constexpr double kYoungs = 70e9, kPoisson = 0.33, kTraction = 70e6;
constexpr const auto& kDisplacement = Elasticity::kUnknowns;
constexpr const auto& kTemperature = Conduction::kUnknowns[0];

const std::vector<std::shared_ptr<const Element>> kElements{std::make_shared<LinearTetrahedron>(),
                                                            std::make_shared<QuadraticTetrahedron>()};

StaticProblem problem(std::shared_ptr<const Element> element, std::shared_ptr<const WeakForm> weak_form)
{
    StaticProblem out;
    out.set_element(std::move(element));
    out.set_weak_form(std::move(weak_form));
    out.set_linear_solver(std::make_shared<BandCholesky>());
    return out;
}

StaticProblem elasticity(std::shared_ptr<const Element> element)
{
    return problem(std::move(element), std::make_shared<Elasticity>(kYoungs, kPoisson));
}

/// Pulled cube whose face x = 0 is held at `root`.
Frame pulled_cube(const Element& element, double root)
{
    Frame frame = fem_test::cube(element, kDisplacement);
    for (int axis = 0; axis < 3; ++axis)
        fem_test::hold(frame, kDisplacement[axis], axis, axis == 0 ? root : 0);
    fem_test::load(frame, element, kDisplacement[0], kTraction);
    return frame;
}

/// Largest distance of an unknown from a field that is linear in position.
double error(const Frame& frame, const Unknown& unknown, int axis, double at_zero, double slope)
{
    double largest = 0;
    for (int n = 0; n < frame.block("nodes").rows(); ++n)
    {
        largest = std::max(
            largest, std::abs(frame.span(unknown.value)[n] - at_zero - slope * frame.span(kNodePosition[axis])[n]));
    }
    return largest;
}

/// Run a spoiled pulled cube and expect `reason` in the message.
template <typename Exception>
void expect_rejects(const std::string& reason, const std::function<void(Frame&)>& spoil,
                    const StaticProblem& model = elasticity(kElements[0]))
{
    Frame frame = pulled_cube(LinearTetrahedron{}, 0);
    spoil(frame);
    try
    {
        model.run(frame);
        FAIL() << "accepted: " << reason;
    }
    catch (const Exception& caught)
    {
        EXPECT_NE(std::string(caught.what()).find(reason), std::string::npos) << caught.what();
    }
}

} // namespace

TEST(StaticProblem, ConstructorRejectsNonPositiveTolerance) { EXPECT_THROW(StaticProblem(0), std::invalid_argument); }

TEST(StaticProblem, SettersRejectNull)
{
    StaticProblem empty;
    EXPECT_THROW(empty.set_element(nullptr), std::invalid_argument);
    EXPECT_THROW(empty.set_weak_form(nullptr), std::invalid_argument);
    EXPECT_THROW(empty.set_linear_solver(nullptr), std::invalid_argument);
}

TEST(StaticProblem, UnknownsRequireWeakForm)
{
    EXPECT_THROW((void)StaticProblem{}.unknowns(), std::logic_error);
    EXPECT_EQ(elasticity(kElements[0]).unknowns().size(), 3u);
}

TEST(StaticProblem, RunRequiresEveryPart)
{
    Frame frame = pulled_cube(LinearTetrahedron{}, 0);
    for (int missing = 0; missing < 3; ++missing)
    {
        StaticProblem partial;
        if (missing != 0)
            partial.set_element(kElements[0]);
        if (missing != 1)
            partial.set_weak_form(std::make_shared<Conduction>(1));
        if (missing != 2)
            partial.set_linear_solver(std::make_shared<BandCholesky>());
        EXPECT_THROW(partial.run(frame), std::logic_error);
    }
}

TEST(StaticProblem, RunReproducesUniaxialTension)
{
    // Hooke's law, on top of a face held at a displacement that is not zero.
    const double strain = kTraction / kYoungs;
    const double root = 5e-4;
    for (const auto& element : kElements)
    {
        Frame frame = pulled_cube(*element, root);
        EXPECT_LT(elasticity(element).run(frame), 1e-10);
        const double tolerance = 1e-9 * strain;
        EXPECT_LT(error(frame, kDisplacement[0], 0, root, strain), tolerance);
        for (int axis = 1; axis < 3; ++axis)
            EXPECT_LT(error(frame, kDisplacement[axis], axis, 0, -kPoisson * strain), tolerance);
    }
}

TEST(StaticProblem, RunReproducesUniformHeatFlow)
{
    // Fourier's law: 23700 W/m² through 237 W/(m K) is 100 K/m.
    for (const auto& element : kElements)
    {
        Frame frame = fem_test::cube(*element, Conduction::kUnknowns);
        fem_test::hold(frame, kTemperature, 0, 300);
        fem_test::load(frame, *element, kTemperature, 23700);
        problem(element, std::make_shared<Conduction>(237)).run(frame);
        EXPECT_LT(error(frame, kTemperature, 0, 300, 100), 1e-8);
    }
}

TEST(StaticProblem, RunKeepsHeldValues)
{
    Frame frame = fem_test::cube(LinearTetrahedron{}, Conduction::kUnknowns);
    const auto value = frame.span(kTemperature.value);
    for (int n = 0; n < frame.block("nodes").rows(); ++n)
    {
        frame.span(kTemperature.held)[n] = 1;
        value[n] = n;
    }
    EXPECT_EQ(problem(kElements[0], std::make_shared<Conduction>(1)).run(frame), 0);
    for (int n = 0; n < frame.block("nodes").rows(); ++n)
        EXPECT_EQ(value[n], n);
}

TEST(StaticProblem, RunRequiresSuppliedInt32ContactMask)
{
    auto model = elasticity(kElements[0]);
    model.set_contact(RigidPlane({1, 0, 0}, 0));
    const std::string instruction = "set nodes.contact_candidate to one int32 0 or 1 per node";
    expect_rejects<std::invalid_argument>(instruction, [](Frame&) {}, model);
    expect_rejects<std::invalid_argument>(
        instruction,
        [](Frame& frame) {
            auto& nodes = frame.block("nodes");
            nodes.insert(kContactCandidate.key, {.dtype = kContactCandidate.dtype});
            nodes.mark_unset(kContactCandidate.key);
        },
        model);
    expect_rejects<std::invalid_argument>(
        instruction,
        [](Frame& frame) { frame.block("nodes").insert(kContactCandidate.key, {.dtype = ATV::ColDType::Acc}); }, model);
}

TEST(StaticProblem, RunAcceptsExplicitEmptyContactSelection)
{
    auto model = elasticity(kElements[0]);
    model.set_contact(RigidPlane({1, 0, 0}, 0));
    Frame frame = pulled_cube(*kElements[0], 0);
    auto& nodes = frame.block("nodes");
    nodes.insert(kContactCandidate.key, {.dtype = kContactCandidate.dtype});
    std::fill_n(frame.span(kContactCandidate).data(), nodes.rows(), 0);
    EXPECT_LT(model.run(frame), 1e-10);
    EXPECT_LT(error(frame, kDisplacement[0], 0, 0, kTraction / kYoungs), 1e-9 * kTraction / kYoungs);
}

TEST(StaticProblem, RunRejectsInvertedElement)
{
    expect_rejects<std::invalid_argument>("element 40 is flat or inverted", [](Frame& frame) {
        const auto nodes = frame.span(kElementNodes);
        std::swap(nodes(40, 0), nodes(40, 1));
    });
}

TEST(StaticProblem, RunRejectsUnknownNode)
{
    for (const int node : {-1, 27})
    {
        expect_rejects<std::invalid_argument>("element 3 names node " + std::to_string(node),
                                              [&](Frame& frame) { frame.span(kElementNodes)(3, 2) = node; });
    }
}

TEST(StaticProblem, RunRejectsMeshOfAnotherElement)
{
    expect_rejects<std::invalid_argument>("10 nodes per element",
                                          [](Frame& frame) { frame = pulled_cube(QuadraticTetrahedron{}, 0); });
}

TEST(StaticProblem, RunRejectsLooseNode)
{
    expect_rejects<std::invalid_argument>("node 27 belongs to no element",
                                          [](Frame& frame) { frame.block("nodes").set_rows(28); });
}

TEST(StaticProblem, RunRejectsMultipleValuesOrLoadsPerComponent)
{
    for (const auto& key : {kDisplacement[0].value, kDisplacement[0].load})
    {
        expect_rejects<std::invalid_argument>("one value and load per node",
                                              [&](Frame& frame) { frame.block("nodes").restride(key.key, 2); });
    }
}

TEST(StaticProblem, RunRejectsUnknownHeldNowhere)
{
    expect_rejects<std::invalid_argument>("no node holds 'uy'", [](Frame& frame) {
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
            frame.span(kDisplacement[1].held)[n] = 0;
    });
}

TEST(StaticProblem, RunRejectsWrongSolution)
{
    // A solver that returns numbers without solving the system.
    struct Broken final : LinearSolver
    {
        [[nodiscard]] ATV::cpu::linalg::RealVector solve(const SparseMatrix& /*matrix*/,
                                                         const ATV::cpu::linalg::RealVector& load) const override
        {
            return load;
        }
    };
    StaticProblem broken = elasticity(kElements[0]);
    broken.set_linear_solver(std::make_shared<Broken>());
    Frame frame = pulled_cube(LinearTetrahedron{}, 0);
    EXPECT_THROW(broken.run(frame), std::runtime_error);
}
