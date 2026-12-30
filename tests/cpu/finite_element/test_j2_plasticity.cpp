#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/j2_plasticity.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "mesh_helpers.h"

using namespace ATV::cpu::fem;

TEST(J2Plasticity, ConstructorRejectsInvalidMaterialAndStoppingRule)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(J2Plasticity(0, 0, 1, 1), std::invalid_argument);
    EXPECT_THROW(J2Plasticity(1, 0.5, 1, 1), std::invalid_argument);
    EXPECT_THROW(J2Plasticity(1, -1, 1, 1), std::invalid_argument);
    EXPECT_THROW(J2Plasticity(1, 0, 0, 1), std::invalid_argument);
    EXPECT_THROW(J2Plasticity(1, 0, inf, 1), std::invalid_argument);
    EXPECT_THROW(J2Plasticity(1, 0, 1, 0), std::invalid_argument);
    EXPECT_THROW(J2Plasticity(1, 0, 1, inf), std::invalid_argument);
    EXPECT_THROW(J2Plasticity(1, 0, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(J2Plasticity(1, 0, 1, 1, inf), std::invalid_argument);
    EXPECT_THROW(J2Plasticity(1, 0, 1, 1, 1e-9, 0), std::invalid_argument);
}

TEST(J2Plasticity, SetElementRejectsUnsupportedInterpolation)
{
    J2Plasticity problem(1, 0, 1, 1);
    EXPECT_THROW(problem.set_element(nullptr), std::invalid_argument);
    EXPECT_THROW(problem.set_element(std::make_shared<LinearTriangle>()), std::invalid_argument);
    EXPECT_THROW(problem.set_element(std::make_shared<LinearSegment>()), std::invalid_argument);
    EXPECT_THROW(problem.set_element(std::make_shared<LinearHexahedron>(HexahedronStrain::Enhanced)),
                 std::invalid_argument);
}

TEST(J2Plasticity, SetLinearSolverRejectsNull)
{
    J2Plasticity problem(1, 0, 1, 1);
    EXPECT_THROW(problem.set_linear_solver(nullptr), std::invalid_argument);
}

TEST(J2Plasticity, RunRequiresOneRowPerQuadraturePoint)
{
    J2Plasticity problem(1, 0, 1, 1);
    auto element = std::make_shared<QuadraticTetrahedron>();
    auto frame = fem_test::cube(*element, Elasticity::kUnknowns, 1);
    frame.blocks.emplace("j2", ATV::cpu::Block(6));
    EXPECT_THROW(problem.run(frame), std::logic_error);
    problem.set_element(element);
    problem.set_linear_solver(std::make_shared<BandCholesky>());
    EXPECT_THROW(problem.run(frame), std::invalid_argument);
}
